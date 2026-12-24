//! The `.strata` file.
//!
//! ```text
//! 0   8   magic
//! 8   4   format version
//! 12  4   zero
//! 16  8   length of the description
//! 24  32  SHA-256 of the description
//! 56  8   zero
//! 64      description, as JSON
//! ..      data, each part starting at a multiple of 64
//! ```
//!
//! Numbers are little-endian and gaps are zero. The description lists every part of the data with
//! its place and SHA-256, so no byte of a file can change without being noticed.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::graph::{self, Plan};
use crate::recipe::Recipe;
use crate::trees::Forest;
use crate::{units, Problems, Result};

pub const FORMAT: u32 = 1;
const MAGIC: [u8; 8] = *b"\x89STRATA\n";
const ALIGN: usize = 64;
const TREES: &str = "trees";

/// A compiled model. It can only be made by passing every check.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    recipe: Recipe,
    plan: Plan,
    data: BTreeMap<String, Forest>,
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
    offset: usize,
    length: usize,
    sha256: String,
}

impl Model {
    pub fn new(
        recipe: Recipe,
        data: BTreeMap<String, Forest>,
        universe: Vec<String>,
        through: String,
    ) -> Result<Model> {
        units::date(&through).map_err(|e| format!("through: {e}"))?;
        for name in data.keys() {
            units::name(name).map_err(|e| format!("data: {e}"))?;
        }
        let mut distinct = std::collections::BTreeSet::new();
        for symbol in &universe {
            units::symbol(symbol).map_err(|e| format!("universe: {e}"))?;
            if !distinct.insert(symbol) {
                return Err(format!("universe: {symbol:?} is listed twice").into());
            }
        }
        if universe.is_empty() {
            return Err("universe: there are no symbols".to_string().into());
        }
        let plan = graph::check(&recipe, &data)?;
        Ok(Model { recipe, plan, data, universe, through })
    }

    pub fn recipe(&self) -> &Recipe {
        &self.recipe
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    pub fn data(&self) -> &BTreeMap<String, Forest> {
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
        let (mut blob, mut parts) = (vec![], vec![]);
        for (name, forest) in &self.data {
            pad(&mut blob);
            let bytes = forest.to_bytes();
            parts.push(Part {
                name: name.clone(),
                kind: TREES.into(),
                offset: blob.len(),
                length: bytes.len(),
                sha256: hex(&bytes),
            });
            blob.extend(bytes);
        }
        let description = Description {
            through: self.through.clone(),
            universe: self.universe.clone(),
            recipe: self.recipe.clone(),
            plan: self.plan.clone(),
            data: parts,
        };
        let text = serde_json::to_vec(&description).expect("a description is always valid JSON");
        let mut out = MAGIC.to_vec();
        out.extend(FORMAT.to_le_bytes());
        out.extend([0; 4]);
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(Sha256::digest(&text));
        out.extend([0; 8]);
        out.extend(text);
        if !blob.is_empty() {
            pad(&mut out);
        }
        out.extend(blob);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Model> {
        let (description, data) = split(bytes)?;
        let mut forests = BTreeMap::new();
        let mut end = 0;
        for part in &description.data {
            let place = format!("data {:?}", part.name);
            let start = aligned(end);
            let stop = part.offset.checked_add(part.length);
            let bytes = stop.and_then(|stop| data.get(part.offset..stop));
            let (Some(bytes), true) = (bytes, part.offset == start) else {
                return Err(format!("{place} is not where it should be").into());
            };
            if data[end..start].iter().any(|b| *b != 0) || hex(bytes) != part.sha256 {
                return Err(format!("{place} is damaged").into());
            }
            if part.kind != TREES {
                return Err(format!("{place} has an unknown kind, {:?}", part.kind).into());
            }
            let forest = Forest::from_bytes(bytes).map_err(|e| format!("{place}: {e}"))?;
            if forests.insert(part.name.clone(), forest).is_some() {
                return Err(format!("{place} is there twice").into());
            }
            end = start + bytes.len();
        }
        if end != data.len() {
            return Err("the file has extra bytes at the end".to_string().into());
        }
        let Description { through, universe, recipe, plan, .. } = description;
        let model = Model::new(recipe, forests, universe, through)?;
        if model.plan != plan {
            return Err("the file's plan does not follow from its recipe".to_string().into());
        }
        Ok(model)
    }

    /// The readable part, for people and other programs.
    pub fn to_json(&self) -> serde_json::Value {
        let bytes = self.to_bytes();
        let (description, _) = split(&bytes).expect("to_bytes writes a valid file");
        serde_json::to_value(description).expect("a description is always valid JSON")
    }
}

fn split(bytes: &[u8]) -> Result<(Description, &[u8])> {
    let fail = |text: &str| Problems::from(text.to_string());
    if !bytes.starts_with(&MAGIC) {
        return Err(fail("this is not a Strata file"));
    }
    let cut = || fail("the file is cut off");
    let (header, rest) = bytes.split_at_checked(ALIGN).ok_or_else(cut)?;
    let version = u32::from_le_bytes(header[8..12].try_into().expect("4 bytes"));
    if version != FORMAT {
        return Err(format!("the file has format {version}; this program reads {FORMAT}").into());
    }
    let length = u64::from_le_bytes(header[16..24].try_into().expect("8 bytes"));
    let length = usize::try_from(length).map_err(|_| cut())?;
    let (text, rest) = rest.split_at_checked(length).ok_or_else(cut)?;
    let zeros = |part: &[u8]| part.iter().all(|b| *b == 0);
    if Sha256::digest(text)[..] != header[24..56]
        || !zeros(&header[12..16])
        || !zeros(&header[56..])
    {
        return Err(fail("the description is damaged"));
    }
    let description: Description =
        serde_json::from_slice(text).map_err(|e| fail(&format!("the description: {e}")))?;
    if description.data.is_empty() {
        return Ok((description, rest));
    }
    let gap = aligned(length) - length;
    let (gap, data) = rest.split_at_checked(gap).ok_or_else(cut)?;
    if !zeros(gap) {
        return Err(fail("the file is damaged after the description"));
    }
    Ok((description, data))
}

fn aligned(n: usize) -> usize {
    n.next_multiple_of(ALIGN)
}

fn pad(out: &mut Vec<u8>) {
    out.resize(aligned(out.len()), 0);
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}
