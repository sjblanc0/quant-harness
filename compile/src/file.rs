//! The `.sco` file.
//!
//! ```text
//! 0   8   magic
//! 8   4   format version
//! 12  4   zero
//! 16  8   length of the contents once unpacked
//! 24  32  SHA-256 of the packed contents
//! 56      contents, packed with DEFLATE
//! ```
//!
//! The contents are the length of the description (8 bytes), the description, and the data one
//! part after another. The description lists each part and its length. Numbers are little-endian.

use std::collections::{BTreeMap, BTreeSet};

use miniz_oxide::{deflate, inflate};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::data::Data;
use crate::graph::{self, Plan, Step};
use crate::network::{Runner, Shape};
use crate::recipe::{Per, Recipe};
use crate::{units, Problems, Result};

pub const FORMAT: u32 = 3;
const MAGIC: [u8; 8] = *b"\x89STRATA\n";
const HEADER: usize = 56;
/// The most a file may unpack to, so that a small one cannot fill the memory.
const MOST_BYTES: usize = 1 << 30;

/// A compiled model. It can only be made by passing every check.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    recipe: Recipe,
    plan: Plan,
    steps: Vec<Step>,
    data: BTreeMap<String, Data>,
    /// By layer: its networks, ready to run.
    runners: BTreeMap<String, Vec<Runner>>,
    universe: Vec<String>,
    through: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Description {
    through: String,
    universe: Vec<String>,
    recipe: Recipe,
    plan: Plan,
    data: Vec<Part>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Part {
    name: String,
    kind: String,
    length: usize,
}

impl Model {
    pub fn new(
        recipe: Recipe,
        data: BTreeMap<String, Data>,
        universe: Vec<String>,
        through: String,
    ) -> Result<Model> {
        units::date(&through).map_err(|e| format!("through: {e}"))?;
        for name in data.keys() {
            units::name(name).map_err(|e| format!("data: {e}"))?;
        }
        let mut distinct = BTreeSet::new();
        for symbol in &universe {
            units::symbol(symbol).map_err(|e| format!("universe: {e}"))?;
            if !distinct.insert(symbol) {
                return Err(format!("universe: {symbol:?} is listed twice").into());
            }
        }
        if universe.is_empty() {
            return Err("universe: there are no symbols".to_string().into());
        }
        let (plan, steps) = graph::check(&recipe, &data, &universe)?;
        let runners = prepare(&steps, &data, universe.len())?;
        Ok(Model { recipe, plan, steps, data, runners, universe, through })
    }

    pub(crate) fn runners(&self) -> &BTreeMap<String, Vec<Runner>> {
        &self.runners
    }

    pub fn recipe(&self) -> &Recipe {
        &self.recipe
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    pub(crate) fn steps(&self) -> &[Step] {
        &self.steps
    }

    pub fn data(&self) -> &BTreeMap<String, Data> {
        &self.data
    }

    pub fn universe(&self) -> &[String] {
        &self.universe
    }

    /// Last day of data it was trained on.
    pub fn through(&self) -> &str {
        &self.through
    }

    /// The same model always gives the same bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let (description, data) = self.contents();
        let text = serde_json::to_vec(&description).expect("a description is always valid JSON");
        let mut contents = (text.len() as u64).to_le_bytes().to_vec();
        contents.extend(text);
        contents.extend(data);
        let packed = deflate::compress_to_vec(&contents, 6);
        let mut out = MAGIC.to_vec();
        out.extend(FORMAT.to_le_bytes());
        out.extend([0; 4]);
        out.extend((contents.len() as u64).to_le_bytes());
        out.extend(Sha256::digest(&packed));
        out.extend(packed);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Model> {
        let contents = unpack(bytes)?;
        let cut = || Problems::from("the file's contents are cut off".to_string());
        let (length, rest) = contents.split_first_chunk::<8>().ok_or_else(cut)?;
        let length = usize::try_from(u64::from_le_bytes(*length)).map_err(|_| cut())?;
        let (text, mut rest) = rest.split_at_checked(length).ok_or_else(cut)?;
        let description: Description =
            serde_json::from_slice(text).map_err(|e| format!("the description: {e}"))?;
        let mut data = BTreeMap::new();
        for part in description.data {
            let place = format!("data {:?}", part.name);
            let (bytes, later) = rest.split_at_checked(part.length).ok_or_else(cut)?;
            rest = later;
            let read = Data::from_bytes(&part.kind, bytes).map_err(|e| format!("{place}: {e}"))?;
            if data.insert(part.name, read).is_some() {
                return Err(format!("{place} is there twice").into());
            }
        }
        if !rest.is_empty() {
            return Err("the file has extra data".to_string().into());
        }
        let model =
            Model::new(description.recipe, data, description.universe, description.through)?;
        if model.plan != description.plan {
            return Err("the file's plan does not follow from its recipe".to_string().into());
        }
        Ok(model)
    }

    /// The description, for people and other programs.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self.contents().0).expect("a description is always valid JSON")
    }

    fn contents(&self) -> (Description, Vec<u8>) {
        let (mut data, mut parts) = (vec![], vec![]);
        for (name, trained) in &self.data {
            let bytes = trained.to_bytes();
            parts.push(Part {
                name: name.clone(),
                kind: trained.kind().into(),
                length: bytes.len(),
            });
            data.extend(bytes);
        }
        let description = Description {
            through: self.through.clone(),
            universe: self.universe.clone(),
            recipe: self.recipe.clone(),
            plan: self.plan.clone(),
            data: parts,
        };
        (description, data)
    }
}

fn prepare(
    steps: &[Step],
    data: &BTreeMap<String, Data>,
    symbols: usize,
) -> Result<BTreeMap<String, Vec<Runner>>> {
    let (mut ready, mut problems) = (BTreeMap::new(), vec![]);
    for step in steps {
        let mut runners = vec![];
        for name in &step.data {
            let Data::Network(network) = &data[name] else { continue };
            let shape = Shape {
                symbols: if step.per == Per::Symbol { symbols } else { 1 },
                history: step.settings.whole("history"),
                features: step.inputs.len(),
                together: step.settings.together(),
            };
            match network.prepare(shape) {
                Ok(runner) => runners.push(runner),
                Err(e) => problems.push(format!("layer {:?}, data {name:?}: {e}", step.name)),
            }
        }
        if !runners.is_empty() {
            ready.insert(step.name.clone(), runners);
        }
    }
    if problems.is_empty() {
        Ok(ready)
    } else {
        Err(Problems(problems))
    }
}

fn unpack(bytes: &[u8]) -> Result<Vec<u8>> {
    let fail = |text: &str| Problems::from(text.to_string());
    if !bytes.starts_with(&MAGIC) {
        return Err(fail(match std::str::from_utf8(bytes) {
            Ok(text) if !text.trim().is_empty() => {
                "this is text, not a compiled model: run `strata compile` on it first"
            }
            _ => "this is not a compiled Strata model",
        }));
    }
    let (header, packed) = bytes.split_at_checked(HEADER).ok_or(fail("the file is cut off"))?;
    let version = u32::from_le_bytes(header[8..12].try_into().expect("4 bytes"));
    if version != FORMAT {
        let compile = "compile the model again";
        return Err(format!("the file has format {version}, not {FORMAT}: {compile}").into());
    }
    if Sha256::digest(packed)[..] != header[24..] || header[12..16] != [0; 4] {
        return Err(fail("the file is damaged or cut off"));
    }
    let length = u64::from_le_bytes(header[16..24].try_into().expect("8 bytes"));
    let length = usize::try_from(length).ok().filter(|n| *n <= MOST_BYTES);
    let length = length.ok_or(fail("the file is too large"))?;
    match inflate::decompress_to_vec_with_limit(packed, length) {
        Ok(contents) if contents.len() == length => Ok(contents),
        _ => Err(fail("the file does not unpack to the length it gives")),
    }
}
