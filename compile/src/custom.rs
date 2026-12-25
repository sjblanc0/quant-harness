//! Layers written by the model's author, as WebAssembly.
//!
//! The code gets numbers and gives numbers. It has no imports, so it cannot reach files, the
//! network, the clock or anything else, and it starts anew for every decision, so the same inputs
//! always give the same result. It is stopped after a fixed number of steps.

use std::fmt;

use wasmi::{
    CompilationMode, Config, Engine, Linker, Module, Store, StoreLimits, StoreLimitsBuilder,
    TrapCode,
};

/// Steps of one run: roughly ten seconds on a laptop.
const MOST_STEPS: u64 = 10_000_000_000;
const MOST_BYTES: usize = 512 << 20;
const MOST_CODE: usize = 32 << 20;
/// How every WebAssembly file starts.
const MAGIC: &[u8] = b"\0asm";

#[derive(Clone)]
pub struct Custom {
    bytes: Vec<u8>,
    module: Module,
}

impl PartialEq for Custom {
    fn eq(&self, other: &Self) -> bool {
        self.bytes == other.bytes
    }
}

impl fmt::Debug for Custom {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Custom({} bytes)", self.bytes.len())
    }
}

impl Custom {
    pub fn is(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC)
    }

    pub fn read(bytes: &[u8]) -> Result<Custom, String> {
        if bytes.len() > MOST_CODE {
            return Err(format!("the code is larger than {} MB", MOST_CODE >> 20));
        }
        let mut config = Config::default();
        config
            .consume_fuel(true)
            .allow_start_fn(false)
            // All of it now, so that broken code is refused here and not at a decision.
            .compilation_mode(CompilationMode::Eager);
        let module = Module::new(&Engine::new(&config), bytes)
            .map_err(|e| format!("the WebAssembly code cannot be used: {e}"))?;
        if let Some(import) = module.imports().next() {
            return Err(format!(
                "the code asks for {}.{}, but it can only have numbers: build it without imports",
                import.module(),
                import.name()
            ));
        }
        let custom = Custom { bytes: bytes.to_vec(), module };
        custom.start(MOST_STEPS)?;
        Ok(custom)
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn start(&self, steps: u64) -> Result<Started, String> {
        let limits = StoreLimitsBuilder::new().memory_size(MOST_BYTES).table_elements(100_000);
        let limits = limits.instances(1).memories(1).tables(8).build();
        let mut store = Store::new(self.module.engine(), limits);
        store.limiter(|limits| limits);
        store.set_fuel(steps).expect("steps are counted");
        let instance = Linker::new(self.module.engine())
            .instantiate_and_start(&mut store, &self.module)
            .map_err(|e| format!("the code does not start: {e}"))?;
        let memory = instance.get_memory(&store, "memory").ok_or("the code exports no memory")?;
        let alloc = instance
            .get_typed_func::<i32, i32>(&store, "alloc")
            .map_err(|_| "the code has to export alloc(bytes: i32) -> i32")?;
        let run = instance
            .get_typed_func::<(i32, i32, i32, i32), i32>(&store, "run")
            .map_err(|_| "the code has to export run(input, symbols, bars, inputs) -> i32")?;
        Ok(Started { store, memory, alloc, run })
    }

    /// `values` is symbols x bars x inputs, the oldest bar first. One result per symbol.
    pub fn run(&self, values: &[f64], symbols: usize, inputs: usize) -> Result<Vec<f64>, String> {
        self.run_within(MOST_STEPS, values, symbols, inputs)
    }

    fn run_within(
        &self,
        steps: u64,
        values: &[f64],
        symbols: usize,
        inputs: usize,
    ) -> Result<Vec<f64>, String> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let size = |n: usize| i32::try_from(n).map_err(|_| "it has too many inputs".to_string());
        let shape = (size(symbols)?, size(values.len() / symbols / inputs)?, size(inputs)?);
        let Started { mut store, memory, alloc, run } = self.start(steps)?;
        let why = |e: wasmi::Error| match e.as_trap_code() {
            Some(TrapCode::OutOfFuel) => "the code takes too long, and was stopped".to_string(),
            _ => format!("the code failed: {e}"),
        };
        // Addresses are unsigned, though WebAssembly has no such type.
        let input = alloc.call(&mut store, size(bytes.len())?).map_err(why)?;
        memory
            .write(&mut store, input as u32 as usize, &bytes)
            .map_err(|_| "alloc gave a place outside the memory")?;
        let output =
            run.call(&mut store, (input, shape.0, shape.1, shape.2)).map_err(why)? as u32 as usize;
        let mut out = vec![0; symbols * 8];
        memory.read(&store, output, &mut out).map_err(|_| "run gave a place outside the memory")?;
        let number = |b: &[u8]| f64::from_le_bytes(b.try_into().expect("eight bytes"));
        Ok(out.chunks_exact(8).map(number).collect())
    }
}

struct Started {
    store: Store<StoreLimits>,
    memory: wasmi::Memory,
    alloc: wasmi::TypedFunc<i32, i32>,
    run: wasmi::TypedFunc<(i32, i32, i32, i32), i32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Code whose `run` has this body, with room for the input at 1024 and a global number.
    fn code(more: &str, body: &str) -> Result<Custom, String> {
        let text = format!(
            r#"(module {more}
                (memory (export "memory") 1)
                (global $kept (mut f64) (f64.const 0))
                (func (export "alloc") (param i32) (result i32) (i32.const 1024))
                (func (export "run") (param $in i32) (param i32 i32 i32) (result i32) {body}))"#
        );
        Custom::read(&wat::parse_str(text).unwrap())
    }

    #[test]
    fn numbers_go_in_and_come_out() {
        let twice = "(f64.store (i32.const 0) (f64.mul (f64.const 2) (f64.load (local.get $in))))
                     (f64.store (i32.const 8) (f64.load offset=24 (local.get $in)))
                     (i32.const 0)";
        let found = code("", twice).unwrap().run(&[1.5, 2.0, 3.0, 4.0], 2, 2);
        assert_eq!(found, Ok(vec![3.0, 4.0]));
    }

    #[test]
    fn nothing_is_kept_from_one_run_to_the_next() {
        let count = "(global.set $kept (f64.add (global.get $kept) (f64.const 1)))
                     (f64.store (i32.const 0) (global.get $kept)) (i32.const 0)";
        let counter = code("", count).unwrap();
        for _ in 0..2 {
            assert_eq!(counter.run(&[0.0], 1, 1), Ok(vec![1.0]));
        }
    }

    #[test]
    fn code_that_misbehaves_is_stopped() {
        let forever = code("", "(loop $on (br $on)) (i32.const 0)").unwrap();
        assert!(forever.run_within(100_000, &[0.0], 1, 1).unwrap_err().contains("too long"));
        // More memory than allowed is not given, and that is all that happens.
        let greedy = "(f64.store (i32.const 0)
            (f64.convert_i32_s (memory.grow (i32.const 60000)))) (i32.const 0)";
        assert_eq!(code("", greedy).unwrap().run(&[0.0], 1, 1), Ok(vec![-1.0]));
        let again = "(func $again (result i32) (i32.add (i32.const 1) (call $again)))";
        for (body, message) in [
            ("(i32.const -8)", "a place outside the memory"),
            ("(i32.load (i32.const -4))", "the code failed"),
            ("unreachable", "the code failed"),
            ("(call $again)", "the code failed"),
        ] {
            let problem = code(again, body).unwrap().run(&[0.0], 1, 1).unwrap_err();
            assert!(problem.contains(message), "{problem}");
        }
        assert!(code("", "(i32.const 0)").unwrap().run(&[0.0; 9000], 1, 1).is_err());
    }

    #[test]
    fn code_can_reach_nothing_else() {
        let import = r#"(import "wasi_snapshot_preview1" "fd_write" (func))"#;
        let problem = code(import, "(i32.const 0)").unwrap_err();
        assert!(problem.contains("fd_write") && problem.contains("without imports"), "{problem}");
        let started = code("(func $f) (start $f)", "(i32.const 0)");
        assert!(started.unwrap_err().contains("start"));
        for (text, message) in [
            ("(module)", "exports no memory"),
            (r#"(module (memory (export "memory") 1))"#, "has to export alloc"),
            (r#"(module (memory (export "memory") 60000))"#, "does not start"),
        ] {
            let problem = Custom::read(&wat::parse_str(text).unwrap()).unwrap_err();
            assert!(problem.contains(message), "{problem}");
        }
        assert!(Custom::read(b"\0asm broken").unwrap_err().contains("cannot be used"));
    }
}
