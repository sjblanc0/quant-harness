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
        Ok(bytes.as_chunks::<N>().0.iter().map(|c| get(*c)).collect())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_come_back() {
        let given = ["close".to_string(), String::new(), "é".to_string()];
        let bytes = names(&given);
        let mut from = Reader(&bytes);
        assert_eq!(from.names().unwrap(), given);
        assert_eq!(from.end(), Ok(()));
        for cut in 0..bytes.len() {
            assert!(Reader(&bytes[..cut]).names().is_err(), "{cut}");
        }
    }

    #[test]
    fn a_hostile_count_reserves_nothing() {
        let bytes = u32::MAX.to_le_bytes();
        assert_eq!(Reader(&bytes).count(1), Err("it is cut off".into()));
        assert!(Reader(&bytes).list(usize::MAX, f64::from_le_bytes).is_err());
        assert!(Reader(&[1, 0, 0, 0, 1, 0, 0, 0, 0xff]).names().is_err()); // no text
    }

    #[test]
    fn numbers_are_little_endian() {
        let mut from = Reader(&[1, 0, 2, 0, 9]);
        assert_eq!(from.list(2, u16::from_le_bytes).unwrap(), [1, 2]);
        assert_eq!(from.end(), Err("extra bytes at the end".into()));
    }
}
