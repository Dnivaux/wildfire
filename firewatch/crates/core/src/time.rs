//! Dates civiles sans dépendance (algorithmes de Howard Hinnant). Les instants sont des « heures depuis 1970-01-01 UTC ».

pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// "YYYY-MM-DDTHH:MM" (UTC) -> heures depuis l'epoch
pub fn parse_hour(s: &str) -> Option<i64> {
    let (date, time) = s.split_once('T')?;
    let mut it = date.split('-');
    let (y, m, d): (i64, u32, u32) = (it.next()?.parse().ok()?, it.next()?.parse().ok()?, it.next()?.parse().ok()?);
    let h: i64 = time.get(0..2)?.parse().ok()?;
    Some(days_from_civil(y, m, d) * 24 + h)
}

/// "YYYY-MM-DDTHH:MM" -> minutes depuis l'epoch (même fuseau que la chaîne)
pub fn parse_minute(s: &str) -> Option<i64> {
    let h = parse_hour(s)?;
    let m: i64 = s.split_once('T')?.1.get(3..5)?.parse().ok()?;
    Some(h * 60 + m)
}

pub fn fmt_hour(h: i64) -> String {
    let (y, m, d) = civil_from_days(h.div_euclid(24));
    format!("{y:04}-{m:02}-{d:02}T{:02}:00", h.rem_euclid(24))
}

/// heure courante (heures depuis l'epoch, UTC)
pub fn now_hour_utc() -> i64 {
    (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) / 3600) as i64
}

/// "YYYY-MM-DD" du jour contenant l'heure `h`
pub fn date_string(h: i64) -> String {
    let (y, m, d) = civil_from_days(h.div_euclid(24));
    format!("{y:04}-{m:02}-{d:02}")
}

/// "YYYY-MM-DD" + n jours
pub fn add_days(date: &str, n: i64) -> Option<String> {
    let mut it = date.split('-');
    let (y, m, d): (i64, u32, u32) = (it.next()?.parse().ok()?, it.next()?.parse().ok()?, it.next()?.parse().ok()?);
    let (y2, m2, d2) = civil_from_days(days_from_civil(y, m, d) + n);
    Some(format!("{y2:04}-{m2:02}-{d2:02}"))
}

pub fn date_of_hour(h: i64) -> (i64, u32, u32) {
    civil_from_days(h.div_euclid(24))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let h = parse_hour("2026-07-12T11:00").unwrap();
        assert_eq!(fmt_hour(h), "2026-07-12T11:00");
        assert_eq!(parse_hour("1970-01-01T00:00"), Some(0));
        assert_eq!(parse_hour("2000-03-01T05:00").unwrap(), days_from_civil(2000, 3, 1) * 24 + 5);
        assert_eq!(date_of_hour(parse_hour("2024-02-29T23:00").unwrap()), (2024, 2, 29));
        assert_eq!(add_days("2026-12-16", -6).as_deref(), Some("2026-12-10"));
        assert_eq!(add_days("2026-03-01", -1).as_deref(), Some("2026-02-28"));
        assert_eq!(date_string(parse_hour("2026-07-12T23:00").unwrap()), "2026-07-12");
        assert_eq!(parse_minute("2026-07-12T17:30"), Some(parse_hour("2026-07-12T17:00").unwrap() * 60 + 30));
    }
}
