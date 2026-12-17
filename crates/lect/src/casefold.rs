//! Exact Python 3.12 Unicode `str.casefold()` and `str.isspace()` parity.

/// Exact match for Python `str.isspace()` / `re \s` across all Unicode codepoints.
#[inline]
pub fn is_py_whitespace(c: char) -> bool {
    let u = c as u32;
    if u <= 0x20 {
        return u == 0x20 || (0x09..=0x0D).contains(&u) || (0x1C..=0x1F).contains(&u);
    }
    matches!(
        u,
        0x85 | 0xA0 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000
    )
}

/// Exact match for Python `str.casefold()` with fast ASCII path.
pub fn casefold_into(input: &str, out: &mut String) {
    out.clear();
    out.reserve(input.len());
    for c in input.chars() {
        if c.is_ascii() {
            out.push(c.to_ascii_lowercase());
            continue;
        }
        if let Some(special) = casefold_override(c) {
            out.push_str(special);
        } else {
            for lc in c.to_lowercase() {
                out.push(lc);
            }
        }
    }
}

/// Fused Python `str.casefold()` + whitespace collapse + trim directly into `Vec<char>`.
/// Eliminates the intermediate UTF-8 `cf_buf` copy on non-ASCII inputs.
pub fn casefold_collapse_ws_into(input: &str, out: &mut Vec<char>) {
    out.clear();
    let mut in_ws = true;
    for c in input.chars() {
        if c.is_ascii() {
            if is_py_whitespace(c) {
                if !in_ws {
                    out.push(' ');
                    in_ws = true;
                }
            } else {
                out.push(c.to_ascii_lowercase());
                in_ws = false;
            }
            continue;
        }
        if is_py_whitespace(c) {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
            continue;
        }
        if let Some(special) = casefold_override(c) {
            for sc in special.chars() {
                if is_py_whitespace(sc) {
                    if !in_ws {
                        out.push(' ');
                        in_ws = true;
                    }
                } else {
                    out.push(sc);
                    in_ws = false;
                }
            }
        } else {
            for lc in c.to_lowercase() {
                if is_py_whitespace(lc) {
                    if !in_ws {
                        out.push(' ');
                        in_ws = true;
                    }
                } else {
                    out.push(lc);
                    in_ws = false;
                }
            }
        }
    }
    if out.last() == Some(&' ') {
        out.pop();
    }
}

#[inline]
fn casefold_override(c: char) -> Option<&'static str> {
    match c as u32 {
        0x00B5 => Some("\u{3BC}"),
        0x00DF => Some("\u{73}\u{73}"),
        0x0149 => Some("\u{2BC}\u{6E}"),
        0x017F => Some("\u{73}"),
        0x01F0 => Some("\u{6A}\u{30C}"),
        0x0345 => Some("\u{3B9}"),
        0x0390 => Some("\u{3B9}\u{308}\u{301}"),
        0x03B0 => Some("\u{3C5}\u{308}\u{301}"),
        0x03C2 => Some("\u{3C3}"),
        0x03D0 => Some("\u{3B2}"),
        0x03D1 => Some("\u{3B8}"),
        0x03D5 => Some("\u{3C6}"),
        0x03D6 => Some("\u{3C0}"),
        0x03F0 => Some("\u{3BA}"),
        0x03F1 => Some("\u{3C1}"),
        0x03F5 => Some("\u{3B5}"),
        0x0587 => Some("\u{565}\u{582}"),
        0x13A0 => Some("\u{13A0}"),
        0x13A1 => Some("\u{13A1}"),
        0x13A2 => Some("\u{13A2}"),
        0x13A3 => Some("\u{13A3}"),
        0x13A4 => Some("\u{13A4}"),
        0x13A5 => Some("\u{13A5}"),
        0x13A6 => Some("\u{13A6}"),
        0x13A7 => Some("\u{13A7}"),
        0x13A8 => Some("\u{13A8}"),
        0x13A9 => Some("\u{13A9}"),
        0x13AA => Some("\u{13AA}"),
        0x13AB => Some("\u{13AB}"),
        0x13AC => Some("\u{13AC}"),
        0x13AD => Some("\u{13AD}"),
        0x13AE => Some("\u{13AE}"),
        0x13AF => Some("\u{13AF}"),
        0x13B0 => Some("\u{13B0}"),
        0x13B1 => Some("\u{13B1}"),
        0x13B2 => Some("\u{13B2}"),
        0x13B3 => Some("\u{13B3}"),
        0x13B4 => Some("\u{13B4}"),
        0x13B5 => Some("\u{13B5}"),
        0x13B6 => Some("\u{13B6}"),
        0x13B7 => Some("\u{13B7}"),
        0x13B8 => Some("\u{13B8}"),
        0x13B9 => Some("\u{13B9}"),
        0x13BA => Some("\u{13BA}"),
        0x13BB => Some("\u{13BB}"),
        0x13BC => Some("\u{13BC}"),
        0x13BD => Some("\u{13BD}"),
        0x13BE => Some("\u{13BE}"),
        0x13BF => Some("\u{13BF}"),
        0x13C0 => Some("\u{13C0}"),
        0x13C1 => Some("\u{13C1}"),
        0x13C2 => Some("\u{13C2}"),
        0x13C3 => Some("\u{13C3}"),
        0x13C4 => Some("\u{13C4}"),
        0x13C5 => Some("\u{13C5}"),
        0x13C6 => Some("\u{13C6}"),
        0x13C7 => Some("\u{13C7}"),
        0x13C8 => Some("\u{13C8}"),
        0x13C9 => Some("\u{13C9}"),
        0x13CA => Some("\u{13CA}"),
        0x13CB => Some("\u{13CB}"),
        0x13CC => Some("\u{13CC}"),
        0x13CD => Some("\u{13CD}"),
        0x13CE => Some("\u{13CE}"),
        0x13CF => Some("\u{13CF}"),
        0x13D0 => Some("\u{13D0}"),
        0x13D1 => Some("\u{13D1}"),
        0x13D2 => Some("\u{13D2}"),
        0x13D3 => Some("\u{13D3}"),
        0x13D4 => Some("\u{13D4}"),
        0x13D5 => Some("\u{13D5}"),
        0x13D6 => Some("\u{13D6}"),
        0x13D7 => Some("\u{13D7}"),
        0x13D8 => Some("\u{13D8}"),
        0x13D9 => Some("\u{13D9}"),
        0x13DA => Some("\u{13DA}"),
        0x13DB => Some("\u{13DB}"),
        0x13DC => Some("\u{13DC}"),
        0x13DD => Some("\u{13DD}"),
        0x13DE => Some("\u{13DE}"),
        0x13DF => Some("\u{13DF}"),
        0x13E0 => Some("\u{13E0}"),
        0x13E1 => Some("\u{13E1}"),
        0x13E2 => Some("\u{13E2}"),
        0x13E3 => Some("\u{13E3}"),
        0x13E4 => Some("\u{13E4}"),
        0x13E5 => Some("\u{13E5}"),
        0x13E6 => Some("\u{13E6}"),
        0x13E7 => Some("\u{13E7}"),
        0x13E8 => Some("\u{13E8}"),
        0x13E9 => Some("\u{13E9}"),
        0x13EA => Some("\u{13EA}"),
        0x13EB => Some("\u{13EB}"),
        0x13EC => Some("\u{13EC}"),
        0x13ED => Some("\u{13ED}"),
        0x13EE => Some("\u{13EE}"),
        0x13EF => Some("\u{13EF}"),
        0x13F0 => Some("\u{13F0}"),
        0x13F1 => Some("\u{13F1}"),
        0x13F2 => Some("\u{13F2}"),
        0x13F3 => Some("\u{13F3}"),
        0x13F4 => Some("\u{13F4}"),
        0x13F5 => Some("\u{13F5}"),
        0x13F8 => Some("\u{13F0}"),
        0x13F9 => Some("\u{13F1}"),
        0x13FA => Some("\u{13F2}"),
        0x13FB => Some("\u{13F3}"),
        0x13FC => Some("\u{13F4}"),
        0x13FD => Some("\u{13F5}"),
        0x1C80 => Some("\u{432}"),
        0x1C81 => Some("\u{434}"),
        0x1C82 => Some("\u{43E}"),
        0x1C83 => Some("\u{441}"),
        0x1C84 => Some("\u{442}"),
        0x1C85 => Some("\u{442}"),
        0x1C86 => Some("\u{44A}"),
        0x1C87 => Some("\u{463}"),
        0x1C88 => Some("\u{A64B}"),
        0x1C89 => Some("\u{1C89}"),
        0x1E96 => Some("\u{68}\u{331}"),
        0x1E97 => Some("\u{74}\u{308}"),
        0x1E98 => Some("\u{77}\u{30A}"),
        0x1E99 => Some("\u{79}\u{30A}"),
        0x1E9A => Some("\u{61}\u{2BE}"),
        0x1E9B => Some("\u{1E61}"),
        0x1E9E => Some("\u{73}\u{73}"),
        0x1F50 => Some("\u{3C5}\u{313}"),
        0x1F52 => Some("\u{3C5}\u{313}\u{300}"),
        0x1F54 => Some("\u{3C5}\u{313}\u{301}"),
        0x1F56 => Some("\u{3C5}\u{313}\u{342}"),
        0x1F80 => Some("\u{1F00}\u{3B9}"),
        0x1F81 => Some("\u{1F01}\u{3B9}"),
        0x1F82 => Some("\u{1F02}\u{3B9}"),
        0x1F83 => Some("\u{1F03}\u{3B9}"),
        0x1F84 => Some("\u{1F04}\u{3B9}"),
        0x1F85 => Some("\u{1F05}\u{3B9}"),
        0x1F86 => Some("\u{1F06}\u{3B9}"),
        0x1F87 => Some("\u{1F07}\u{3B9}"),
        0x1F88 => Some("\u{1F00}\u{3B9}"),
        0x1F89 => Some("\u{1F01}\u{3B9}"),
        0x1F8A => Some("\u{1F02}\u{3B9}"),
        0x1F8B => Some("\u{1F03}\u{3B9}"),
        0x1F8C => Some("\u{1F04}\u{3B9}"),
        0x1F8D => Some("\u{1F05}\u{3B9}"),
        0x1F8E => Some("\u{1F06}\u{3B9}"),
        0x1F8F => Some("\u{1F07}\u{3B9}"),
        0x1F90 => Some("\u{1F20}\u{3B9}"),
        0x1F91 => Some("\u{1F21}\u{3B9}"),
        0x1F92 => Some("\u{1F22}\u{3B9}"),
        0x1F93 => Some("\u{1F23}\u{3B9}"),
        0x1F94 => Some("\u{1F24}\u{3B9}"),
        0x1F95 => Some("\u{1F25}\u{3B9}"),
        0x1F96 => Some("\u{1F26}\u{3B9}"),
        0x1F97 => Some("\u{1F27}\u{3B9}"),
        0x1F98 => Some("\u{1F20}\u{3B9}"),
        0x1F99 => Some("\u{1F21}\u{3B9}"),
        0x1F9A => Some("\u{1F22}\u{3B9}"),
        0x1F9B => Some("\u{1F23}\u{3B9}"),
        0x1F9C => Some("\u{1F24}\u{3B9}"),
        0x1F9D => Some("\u{1F25}\u{3B9}"),
        0x1F9E => Some("\u{1F26}\u{3B9}"),
        0x1F9F => Some("\u{1F27}\u{3B9}"),
        0x1FA0 => Some("\u{1F60}\u{3B9}"),
        0x1FA1 => Some("\u{1F61}\u{3B9}"),
        0x1FA2 => Some("\u{1F62}\u{3B9}"),
        0x1FA3 => Some("\u{1F63}\u{3B9}"),
        0x1FA4 => Some("\u{1F64}\u{3B9}"),
        0x1FA5 => Some("\u{1F65}\u{3B9}"),
        0x1FA6 => Some("\u{1F66}\u{3B9}"),
        0x1FA7 => Some("\u{1F67}\u{3B9}"),
        0x1FA8 => Some("\u{1F60}\u{3B9}"),
        0x1FA9 => Some("\u{1F61}\u{3B9}"),
        0x1FAA => Some("\u{1F62}\u{3B9}"),
        0x1FAB => Some("\u{1F63}\u{3B9}"),
        0x1FAC => Some("\u{1F64}\u{3B9}"),
        0x1FAD => Some("\u{1F65}\u{3B9}"),
        0x1FAE => Some("\u{1F66}\u{3B9}"),
        0x1FAF => Some("\u{1F67}\u{3B9}"),
        0x1FB2 => Some("\u{1F70}\u{3B9}"),
        0x1FB3 => Some("\u{3B1}\u{3B9}"),
        0x1FB4 => Some("\u{3AC}\u{3B9}"),
        0x1FB6 => Some("\u{3B1}\u{342}"),
        0x1FB7 => Some("\u{3B1}\u{342}\u{3B9}"),
        0x1FBC => Some("\u{3B1}\u{3B9}"),
        0x1FBE => Some("\u{3B9}"),
        0x1FC2 => Some("\u{1F74}\u{3B9}"),
        0x1FC3 => Some("\u{3B7}\u{3B9}"),
        0x1FC4 => Some("\u{3AE}\u{3B9}"),
        0x1FC6 => Some("\u{3B7}\u{342}"),
        0x1FC7 => Some("\u{3B7}\u{342}\u{3B9}"),
        0x1FCC => Some("\u{3B7}\u{3B9}"),
        0x1FD2 => Some("\u{3B9}\u{308}\u{300}"),
        0x1FD3 => Some("\u{3B9}\u{308}\u{301}"),
        0x1FD6 => Some("\u{3B9}\u{342}"),
        0x1FD7 => Some("\u{3B9}\u{308}\u{342}"),
        0x1FE2 => Some("\u{3C5}\u{308}\u{300}"),
        0x1FE3 => Some("\u{3C5}\u{308}\u{301}"),
        0x1FE4 => Some("\u{3C1}\u{313}"),
        0x1FE6 => Some("\u{3C5}\u{342}"),
        0x1FE7 => Some("\u{3C5}\u{308}\u{342}"),
        0x1FF2 => Some("\u{1F7C}\u{3B9}"),
        0x1FF3 => Some("\u{3C9}\u{3B9}"),
        0x1FF4 => Some("\u{3CE}\u{3B9}"),
        0x1FF6 => Some("\u{3C9}\u{342}"),
        0x1FF7 => Some("\u{3C9}\u{342}\u{3B9}"),
        0x1FFC => Some("\u{3C9}\u{3B9}"),
        0xA7CB => Some("\u{A7CB}"),
        0xA7CC => Some("\u{A7CC}"),
        0xA7CE => Some("\u{A7CE}"),
        0xA7D2 => Some("\u{A7D2}"),
        0xA7D4 => Some("\u{A7D4}"),
        0xA7DA => Some("\u{A7DA}"),
        0xA7DC => Some("\u{A7DC}"),
        0xAB70 => Some("\u{13A0}"),
        0xAB71 => Some("\u{13A1}"),
        0xAB72 => Some("\u{13A2}"),
        0xAB73 => Some("\u{13A3}"),
        0xAB74 => Some("\u{13A4}"),
        0xAB75 => Some("\u{13A5}"),
        0xAB76 => Some("\u{13A6}"),
        0xAB77 => Some("\u{13A7}"),
        0xAB78 => Some("\u{13A8}"),
        0xAB79 => Some("\u{13A9}"),
        0xAB7A => Some("\u{13AA}"),
        0xAB7B => Some("\u{13AB}"),
        0xAB7C => Some("\u{13AC}"),
        0xAB7D => Some("\u{13AD}"),
        0xAB7E => Some("\u{13AE}"),
        0xAB7F => Some("\u{13AF}"),
        0xAB80 => Some("\u{13B0}"),
        0xAB81 => Some("\u{13B1}"),
        0xAB82 => Some("\u{13B2}"),
        0xAB83 => Some("\u{13B3}"),
        0xAB84 => Some("\u{13B4}"),
        0xAB85 => Some("\u{13B5}"),
        0xAB86 => Some("\u{13B6}"),
        0xAB87 => Some("\u{13B7}"),
        0xAB88 => Some("\u{13B8}"),
        0xAB89 => Some("\u{13B9}"),
        0xAB8A => Some("\u{13BA}"),
        0xAB8B => Some("\u{13BB}"),
        0xAB8C => Some("\u{13BC}"),
        0xAB8D => Some("\u{13BD}"),
        0xAB8E => Some("\u{13BE}"),
        0xAB8F => Some("\u{13BF}"),
        0xAB90 => Some("\u{13C0}"),
        0xAB91 => Some("\u{13C1}"),
        0xAB92 => Some("\u{13C2}"),
        0xAB93 => Some("\u{13C3}"),
        0xAB94 => Some("\u{13C4}"),
        0xAB95 => Some("\u{13C5}"),
        0xAB96 => Some("\u{13C6}"),
        0xAB97 => Some("\u{13C7}"),
        0xAB98 => Some("\u{13C8}"),
        0xAB99 => Some("\u{13C9}"),
        0xAB9A => Some("\u{13CA}"),
        0xAB9B => Some("\u{13CB}"),
        0xAB9C => Some("\u{13CC}"),
        0xAB9D => Some("\u{13CD}"),
        0xAB9E => Some("\u{13CE}"),
        0xAB9F => Some("\u{13CF}"),
        0xABA0 => Some("\u{13D0}"),
        0xABA1 => Some("\u{13D1}"),
        0xABA2 => Some("\u{13D2}"),
        0xABA3 => Some("\u{13D3}"),
        0xABA4 => Some("\u{13D4}"),
        0xABA5 => Some("\u{13D5}"),
        0xABA6 => Some("\u{13D6}"),
        0xABA7 => Some("\u{13D7}"),
        0xABA8 => Some("\u{13D8}"),
        0xABA9 => Some("\u{13D9}"),
        0xABAA => Some("\u{13DA}"),
        0xABAB => Some("\u{13DB}"),
        0xABAC => Some("\u{13DC}"),
        0xABAD => Some("\u{13DD}"),
        0xABAE => Some("\u{13DE}"),
        0xABAF => Some("\u{13DF}"),
        0xABB0 => Some("\u{13E0}"),
        0xABB1 => Some("\u{13E1}"),
        0xABB2 => Some("\u{13E2}"),
        0xABB3 => Some("\u{13E3}"),
        0xABB4 => Some("\u{13E4}"),
        0xABB5 => Some("\u{13E5}"),
        0xABB6 => Some("\u{13E6}"),
        0xABB7 => Some("\u{13E7}"),
        0xABB8 => Some("\u{13E8}"),
        0xABB9 => Some("\u{13E9}"),
        0xABBA => Some("\u{13EA}"),
        0xABBB => Some("\u{13EB}"),
        0xABBC => Some("\u{13EC}"),
        0xABBD => Some("\u{13ED}"),
        0xABBE => Some("\u{13EE}"),
        0xABBF => Some("\u{13EF}"),
        0xFB00 => Some("\u{66}\u{66}"),
        0xFB01 => Some("\u{66}\u{69}"),
        0xFB02 => Some("\u{66}\u{6C}"),
        0xFB03 => Some("\u{66}\u{66}\u{69}"),
        0xFB04 => Some("\u{66}\u{66}\u{6C}"),
        0xFB05 => Some("\u{73}\u{74}"),
        0xFB06 => Some("\u{73}\u{74}"),
        0xFB13 => Some("\u{574}\u{576}"),
        0xFB14 => Some("\u{574}\u{565}"),
        0xFB15 => Some("\u{574}\u{56B}"),
        0xFB16 => Some("\u{57E}\u{576}"),
        0xFB17 => Some("\u{574}\u{56D}"),
        0x10D50 => Some("\u{10D50}"),
        0x10D51 => Some("\u{10D51}"),
        0x10D52 => Some("\u{10D52}"),
        0x10D53 => Some("\u{10D53}"),
        0x10D54 => Some("\u{10D54}"),
        0x10D55 => Some("\u{10D55}"),
        0x10D56 => Some("\u{10D56}"),
        0x10D57 => Some("\u{10D57}"),
        0x10D58 => Some("\u{10D58}"),
        0x10D59 => Some("\u{10D59}"),
        0x10D5A => Some("\u{10D5A}"),
        0x10D5B => Some("\u{10D5B}"),
        0x10D5C => Some("\u{10D5C}"),
        0x10D5D => Some("\u{10D5D}"),
        0x10D5E => Some("\u{10D5E}"),
        0x10D5F => Some("\u{10D5F}"),
        0x10D60 => Some("\u{10D60}"),
        0x10D61 => Some("\u{10D61}"),
        0x10D62 => Some("\u{10D62}"),
        0x10D63 => Some("\u{10D63}"),
        0x10D64 => Some("\u{10D64}"),
        0x10D65 => Some("\u{10D65}"),
        0x16EA0 => Some("\u{16EA0}"),
        0x16EA1 => Some("\u{16EA1}"),
        0x16EA2 => Some("\u{16EA2}"),
        0x16EA3 => Some("\u{16EA3}"),
        0x16EA4 => Some("\u{16EA4}"),
        0x16EA5 => Some("\u{16EA5}"),
        0x16EA6 => Some("\u{16EA6}"),
        0x16EA7 => Some("\u{16EA7}"),
        0x16EA8 => Some("\u{16EA8}"),
        0x16EA9 => Some("\u{16EA9}"),
        0x16EAA => Some("\u{16EAA}"),
        0x16EAB => Some("\u{16EAB}"),
        0x16EAC => Some("\u{16EAC}"),
        0x16EAD => Some("\u{16EAD}"),
        0x16EAE => Some("\u{16EAE}"),
        0x16EAF => Some("\u{16EAF}"),
        0x16EB0 => Some("\u{16EB0}"),
        0x16EB1 => Some("\u{16EB1}"),
        0x16EB2 => Some("\u{16EB2}"),
        0x16EB3 => Some("\u{16EB3}"),
        0x16EB4 => Some("\u{16EB4}"),
        0x16EB5 => Some("\u{16EB5}"),
        0x16EB6 => Some("\u{16EB6}"),
        0x16EB7 => Some("\u{16EB7}"),
        0x16EB8 => Some("\u{16EB8}"),
        _ => None,
    }
}
