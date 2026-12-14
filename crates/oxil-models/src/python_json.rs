//! Python `json.dumps(v, ensure_ascii=False)` compatible JSON serializer for `Qwen4` tool schemas
//! and historical tool-call arguments.
//!
//! Matches Python's default separators (`", "` and `": "`), insertion-order keys (via workspace
//! `serde_json` `preserve_order`), and CPython `PyOS_double_to_string('r', Py_DTSF_ADD_DOT_0)`
//! shortest round-to-nearest ties-to-even float formatting (backed by `serde_json`'s
//! `CompactFormatter` / Schubfach4 digit generator, normalized to Python's `< -4` / `>= 16`
//! scientific notation cutoffs and signed two-digit zero-padded exponents such as `1e-05`, `1e-06`,
//! `1e+16`).
//!
//! # Numeric Scope
//!
//! Parity covers `serde_json::Value`'s native `i64`/`u64` and finite IEEE-754 `f64` ranges (with
//! `serde_json` `float_roundtrip` enabled for correctly-rounded float parsing). Arbitrary-precision
//! integers outside `i64::MIN..=u64::MAX` and JSON `-0` follow `serde_json::Value`'s pre-existing
//! `f64` representation because enabling `arbitrary_precision` workspace-wide is out of scope.

use std::io;

use serde::Serialize;
use serde_json::Value;
use serde_json::ser::{CompactFormatter, Formatter};

/// Formatter matching Python `json.dumps(v, ensure_ascii=False)` default separators and `f64`
/// representation.
struct PythonJsonFormatter;

impl Formatter for PythonJsonFormatter {
    fn begin_array_value<W>(&mut self, writer: &mut W, first: bool) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W>(&mut self, writer: &mut W, first: bool) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W>(&mut self, writer: &mut W) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        writer.write_all(b": ")
    }

    fn write_f64<W>(&mut self, writer: &mut W, value: f64) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        write_python_f64(writer, value)
    }
}

/// Parses a positive finite decimal or scientific string emitted by [`CompactFormatter::write_f64`]
/// into `(significant_digits, base10_exp)` where `value == d_0.d_1... * 10^exp`.
fn parse_decimal_digits_and_exp(raw: &str) -> io::Result<(String, i32)> {
    let (mut digits, exp) = if let Some((mantissa, exp_str)) =
        raw.split_once('e').or_else(|| raw.split_once('E'))
    {
        let exp: i32 = exp_str
            .parse()
            .map_err(|_| io::Error::other("invalid scientific float exponent"))?;
        let mut digits = String::with_capacity(mantissa.len());
        for ch in mantissa.chars() {
            if ch != '.' {
                digits.push(ch);
            }
        }
        (digits, exp)
    } else {
        let (int_part, frac_part) = raw.split_once('.').unwrap_or((raw, ""));
        if int_part == "0" {
            let nz = frac_part
                .bytes()
                .position(|b| b != b'0')
                .ok_or_else(|| io::Error::other("unexpected zero fraction"))?;
            let exp = -(i32::try_from(nz).map_err(|_| io::Error::other("exp overflow"))? + 1);
            (frac_part[nz..].to_owned(), exp)
        } else {
            let exp =
                i32::try_from(int_part.len()).map_err(|_| io::Error::other("exp overflow"))? - 1;
            let mut digits = String::with_capacity(int_part.len() + frac_part.len());
            digits.push_str(int_part);
            digits.push_str(frac_part);
            (digits, exp)
        }
    };

    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    Ok((digits, exp))
}

/// Formats a finite `f64` identically to Python `json.dumps` (`repr(float)`).
fn write_python_f64<W>(writer: &mut W, value: f64) -> io::Result<()>
where
    W: ?Sized + io::Write,
{
    if !value.is_finite() {
        return writer.write_all(b"null");
    }
    if value == 0.0 {
        return writer.write_all(if value.is_sign_negative() {
            b"-0.0"
        } else {
            b"0.0"
        });
    }
    if value.is_sign_negative() {
        writer.write_all(b"-")?;
    }

    let mut raw = Vec::with_capacity(32);
    CompactFormatter.write_f64(&mut raw, value.abs())?;
    let raw_str =
        std::str::from_utf8(&raw).map_err(|_| io::Error::other("non-utf8 float buffer"))?;
    let (digits, exp) = parse_decimal_digits_and_exp(raw_str)?;

    if !(-4..16).contains(&exp) {
        if digits.len() == 1 {
            writer.write_all(digits.as_bytes())?;
        } else {
            writer.write_all(&digits.as_bytes()[..1])?;
            writer.write_all(b".")?;
            writer.write_all(&digits.as_bytes()[1..])?;
        }
        writer.write_all(if exp >= 0 { b"e+" } else { b"e-" })?;
        write!(writer, "{:02}", exp.unsigned_abs())
    } else if exp < 0 {
        writer.write_all(b"0.")?;
        let leading_zeros = usize::try_from(-exp - 1).unwrap_or(0);
        for _ in 0..leading_zeros {
            writer.write_all(b"0")?;
        }
        writer.write_all(digits.as_bytes())
    } else {
        let int_digits = usize::try_from(exp + 1).unwrap_or(1);
        if int_digits >= digits.len() {
            writer.write_all(digits.as_bytes())?;
            for _ in 0..(int_digits - digits.len()) {
                writer.write_all(b"0")?;
            }
            writer.write_all(b".0")
        } else {
            writer.write_all(&digits.as_bytes()[..int_digits])?;
            writer.write_all(b".")?;
            writer.write_all(&digits.as_bytes()[int_digits..])
        }
    }
}

/// Serializes a [`Value`] using Python `json.dumps(v, ensure_ascii=False)` formatting rules.
#[must_use]
pub(crate) fn to_python_json_string(value: &Value) -> String {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PythonJsonFormatter);
    if value.serialize(&mut ser).is_ok()
        && let Ok(s) = String::from_utf8(buf)
    {
        return s;
    }
    serde_json::to_string(value).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt_f64(v: f64) -> String {
        let mut out = Vec::new();
        assert!(write_python_f64(&mut out, v).is_ok());
        String::from_utf8(out).unwrap_or_default()
    }

    #[test]
    fn float_formatting_matches_python_json_dumps_thresholds_and_ties() {
        let cases: &[(f64, &str)] = &[
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (-1.0, "-1.0"),
            (0.1, "0.1"),
            (0.0001, "0.0001"),
            (0.000_01, "1e-05"),
            (0.000_001, "1e-06"),
            (1.2345e-5, "1.2345e-05"),
            (-1.2345e-5, "-1.2345e-05"),
            (1.2345e-4, "0.00012345"),
            (1e15, "1000000000000000.0"),
            (1e15_f64 + 0.25, "1000000000000000.2"),
            (-(1e15_f64 + 0.25), "-1000000000000000.2"),
            (1e15_f64 + 0.75, "1000000000000000.8"),
            (-(1e15_f64 + 0.75), "-1000000000000000.8"),
            (1e16, "1e+16"),
            (1e-100, "1e-100"),
            (1e100, "1e+100"),
            (5e-324, "5e-324"),
            (1.797_693_134_862_315_7e308, "1.7976931348623157e+308"),
        ];
        for &(val, expected) in cases {
            assert_eq!(fmt_f64(val), expected, "mismatch for {val:?}");
        }
    }

    #[test]
    fn float_roundtrip_and_integer_boundaries_match_scope() {
        let parsed: Value = serde_json::from_str(
            r#"{"min":0.00001,"step":0.000001,"edge":9.999999999999999e-5,"tie":1000000000000000.25,"max":1e+16,"i_min":-9223372036854775808,"i_max":9223372036854775807,"u_max":18446744073709551615,"below_i64":-9223372036854775809,"above_u64":18446744073709551616,"neg_zero":-0}"#,
        )
        .unwrap_or(Value::Null);
        assert_eq!(
            to_python_json_string(&parsed),
            r#"{"min": 1e-05, "step": 1e-06, "edge": 9.999999999999999e-05, "tie": 1000000000000000.2, "max": 1e+16, "i_min": -9223372036854775808, "i_max": 9223372036854775807, "u_max": 18446744073709551615, "below_i64": -9.223372036854776e+18, "above_u64": 1.8446744073709552e+19, "neg_zero": -0.0}"#
        );
    }

    #[test]
    fn unicode_escapes_and_empty_containers_match_python() {
        let parsed: Value = serde_json::from_str(
            r#"{"text":"Café 🚀 日本語 \"q\" \\ \n\t","empty_obj":{},"empty_arr":[],"ok":true,"off":false,"none":null}"#,
        )
        .unwrap_or(Value::Null);
        assert_eq!(
            to_python_json_string(&parsed),
            r#"{"text": "Café 🚀 日本語 \"q\" \\ \n\t", "empty_obj": {}, "empty_arr": [], "ok": true, "off": false, "none": null}"#
        );
    }
}
