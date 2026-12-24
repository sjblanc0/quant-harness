//! Reading and writing trained numbers. All are little-endian.

pub struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (now, later) = self.0.split_at_checked(n).ok_or("it is cut off")?;
        self.0 = later;
        Ok(now)
    }

    pub fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        Ok(self.take(N)?.try_into().expect("take returns N bytes"))
    }

    /// How many items follow. Refuses more than the remaining bytes could hold.
    pub fn count(&mut self, smallest: usize) -> Result<usize, String> {
        let n = u32::from_le_bytes(self.array()?) as usize;
        if n > self.0.len() / smallest {
            return Err("it is cut off".into());
        }
        Ok(n)
    }

    pub fn list<T, const N: usize>(
        &mut self,
        n: usize,
        get: fn([u8; N]) -> T,
    ) -> Result<Vec<T>, String> {
        let bytes = self.take(n.checked_mul(N).ok_or("it is cut off")?)?;
        Ok(bytes.chunks_exact(N).map(|c| get(c.try_into().expect("chunks of N"))).collect())
    }

    pub fn names(&mut self) -> Result<Vec<String>, String> {
        (0..self.count(4)?)
            .map(|_| {
                let length = self.count(1)?;
                String::from_utf8(self.take(length)?.to_vec()).map_err(|e| e.to_string())
            })
            .collect()
    }

    pub fn end(&self) -> Result<(), String> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err("extra bytes at the end".into())
        }
    }
}

pub fn count(out: &mut Vec<u8>, n: usize) {
    out.extend((n as u32).to_le_bytes());
}

pub fn names(names: &[String]) -> Vec<u8> {
    let mut out = vec![];
    count(&mut out, names.len());
    for name in names {
        count(&mut out, name.len());
        out.extend(name.as_bytes());
    }
    out
}
