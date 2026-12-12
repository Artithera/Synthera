//! Fixed byte budget. Keep ordinary prose in every stage and vary controlled examples.
use synthera::Result;

const PEOPLE: [&str; 8] = [
    "Dava", "Mekko", "Vinna", "Tobis", "Pella", "Yanni", "Sullo", "Rikki",
];
const OBJECTS: [&str; 8] = [
    "pebble", "scarf", "basket", "button", "lantern", "ribbon", "ticket", "puzzle",
];
const COLORS: [&str; 8] = [
    "violet", "orange", "green", "white", "purple", "silver", "black", "yellow",
];

fn lesson(stage: usize, i: usize) -> String {
    let a = PEOPLE[i % 8];
    let b = PEOPLE[(i + 1 + i / 8 % 6) % 8];
    let item = OBJECTS[(3 * i + i / 8) % 8];
    let color = COLORS[(5 * i + i / 8) % 8];
    let other = COLORS[(5 * i + i / 8 + 3) % 8];
    match stage {
        0=>format!("The word {item} is spelled {}. {a} saw a {color} {item}.", item.chars().map(|x|x.to_string()).collect::<Vec<_>>().join(" ")),
        1=>format!("{a} carried a {color} {item}. {b} carried a {other} one. The {item} belonging to {a} was {color}."),
        2=>format!("Before the storm, {a} hid a {item} under a bench. It stayed dry because the bench sheltered it. Afterwards {a} found the {item} there."),
        3=>format!("At first {a} owned the {item}. Then {a} gave it to {b}. It used to belong to {a}, but now {b} owns it."),
        _=>format!("{b} needed a {item} for a game. {a} had two. What could happen next? {a} shared a {color} {item} with {b}. Now they could both play because each had one.")
    }
}

pub(super) fn mix(prose: &[u8]) -> Result<Vec<u8>> {
    if prose.len() < 4096 {
        return Err("curriculum requires at least 4 KiB of prose".into());
    }
    let mut out = Vec::with_capacity(prose.len());
    let mut cursor = 0;
    for stage in 0..5 {
        let end = prose.len() * (stage + 1) / 5;
        let limit = (end - out.len()) / 4;
        let mut used = 0;
        for i in 0.. {
            let sentence = format!("\n{}\n", lesson(stage, i));
            if used + sentence.len() > limit {
                break;
            }
            used += sentence.len();
            out.extend_from_slice(sentence.as_bytes());
        }
        let count = end - out.len();
        out.extend_from_slice(&prose[cursor..cursor + count]);
        cursor += count;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_stages_fit_and_preserve_budget() {
        let input = vec![b'!'; 4097];
        let data = mix(&input).unwrap();
        assert_eq!(data.len(), input.len());
        assert!(data.iter().filter(|&&b| b == b'!').count() >= input.len() * 3 / 4);
        let text = String::from_utf8(data).unwrap();
        for stage in 0..5 {
            assert!(text.contains(&lesson(stage, 0)));
        }
        assert!(mix(b"too short").is_err());
    }
}
