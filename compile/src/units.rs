//! Small text values: names, dates, durations and schedules.

/// Seconds in "30s", "5m", "2h" or "1D".
pub fn duration(text: &str) -> Result<u64, String> {
    let wrong = || format!("{text:?} should be a duration such as 30s, 5m, 2h or 1D");
    let unit = match text.chars().last() {
        Some('s') => 1,
        Some('m') => 60,
        Some('h') => 3600,
        Some('D') => 86_400,
        _ => return Err(wrong()),
    };
    let digits = &text[..text.len() - 1];
    if digits.is_empty() || digits.starts_with('0') || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(wrong());
    }
    let count: u32 = digits.parse().map_err(|_| wrong())?;
    Ok(u64::from(count) * unit)
}

/// "every 30m [from open+6m] [to close-10m]", "daily at close+5m" or "every 5 sessions at close+5m".
pub fn schedule(text: &str) -> Result<(), String> {
    let wrong = |why: &str| {
        format!("decide = {text:?}: {why}; write \"every 30m from open+6m to close-10m\" \"daily at close+5m\" or \"every 5 sessions at close+5m\"")
    };
    let words: Vec<&str> = text.split(' ').collect();
    match words.as_slice() {
        ["daily", "at", when] => anchor(when).map_err(|e| wrong(&e)),
        ["every", count, "sessions", "at", when] => match count.parse::<u16>() {
            Ok(2..=250) => anchor(when).map_err(|e| wrong(&e)),
            _ => Err(wrong("use 2 to 250 sessions")),
        },
        ["every", step, rest @ ..] => {
            duration(step).map_err(|e| wrong(&e))?;
            let anchors: &[&str] = match rest {
                [] => &[],
                ["from", a] | ["to", a] => &[a],
                ["from", a, "to", b] => &[a, b],
                _ => return Err(wrong("not understood")),
            };
            anchors.iter().try_for_each(|a| anchor(a).map_err(|e| wrong(&e)))
        }
        _ => Err(wrong("not understood")),
    }
}

/// "open" or "close", with an offset such as "+6m".
pub fn anchor(text: &str) -> Result<(), String> {
    let rest = text.strip_prefix("open").or_else(|| text.strip_prefix("close"));
    match rest {
        Some("") => Ok(()),
        Some(offset) if offset.starts_with(['+', '-']) => duration(&offset[1..]).map(drop),
        _ => Err(format!("{text:?} should start with open or close")),
    }
}

/// Names of models, pipes, fields, layers and data: they end up in paths and references.
pub fn name(text: &str) -> Result<(), String> {
    let fine = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
    if text.is_empty() || text.len() > 60 || !text.bytes().all(fine) {
        return Err(format!("{text:?} is not a name: use up to 60 letters, digits, '-' and '_'"));
    }
    Ok(())
}

/// The name of a layer or of something in memory. Those of a block have several, with dots between.
pub fn path(text: &str) -> Result<(), String> {
    text.split('.').try_for_each(name).map_err(|_| name(text).unwrap_err())
}

pub fn symbol(text: &str) -> Result<(), String> {
    if text.is_empty() || text.len() > 40 || !text.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(format!("{text:?} is not a symbol"));
    }
    Ok(())
}

/// A real calendar day, "YYYY-MM-DD".
pub fn date(text: &str) -> Result<(), String> {
    let wrong = || format!("{text:?} should be a date such as 2024-12-31");
    let b = text.as_bytes();
    let shape = b.len() == 10
        && b.iter().enumerate().all(|(i, c)| match i {
            4 | 7 => *c == b'-',
            _ => c.is_ascii_digit(),
        });
    if !shape {
        return Err(wrong());
    }
    let number = |from: usize, to: usize| text[from..to].parse::<u32>().map_err(|_| wrong());
    let (year, month, day) = (number(0, 4)?, number(5, 7)?, number(8, 10)?);
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days = match month {
        2 => 28 + u32::from(leap),
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => 0,
    };
    if day == 0 || day > days {
        return Err(wrong());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations() {
        assert_eq!(duration("90m"), Ok(5400));
        assert_eq!(duration("1D"), Ok(86_400));
        for bad in ["", "m", "0m", "05m", "1.5h", "-1m", "5M", "5", "99999999999m", "5é"] {
            assert!(duration(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn schedules() {
        for good in [
            "every 5m",
            "every 30m from open+6m to close-10m",
            "daily at close+5m",
            "every 5 sessions at close+5m",
        ] {
            assert_eq!(schedule(good), Ok(()));
        }
        for bad in [
            "",
            "hourly",
            "every 5m from noon",
            "daily at open+",
            "every 5m to close from open",
            "every 1 sessions at open",
            "every 5 sessions",
        ] {
            assert!(schedule(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn dates() {
        assert!(date("2024-02-29").is_ok());
        for bad in ["2023-02-29", "2024-13-01", "2024-1-01", "2024-00-10", "20240101", "२०२४-01"]
        {
            assert!(date(bad).is_err(), "{bad}");
        }
    }
}
