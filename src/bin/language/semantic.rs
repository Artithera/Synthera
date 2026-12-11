//! Frozen paired context probes; no labels are used for training.
use synthera::model::{Model, START};

// Two contexts exchange the relevant facts, preserving the same final suffix
// and candidate vocabulary. Both answers must be ranked correctly for a win.
const PAIRS: [(&str, &str, &str, &str, &str); 8] = [
    ("Mila had a red hat. Theo had a blue hat. Mila went to play. Her hat was ", "Mila had a blue hat. Theo had a red hat. Mila went to play. Her hat was ", "red", "blue", "attribute"),
    ("Lena put the key in a box and the coin in a bag. She looked for the key. It was in the ", "Lena put the key in a bag and the coin in a box. She looked for the key. It was in the ", "box", "bag", "location"),
    ("A boy was hungry and a girl was thirsty. The boy wanted some ", "A boy was thirsty and a girl was hungry. The boy wanted some ", "food", "water", "cause"),
    ("Nora likes apples. Emma likes pears. Nora was given her favorite fruit. The fruit was ", "Nora likes pears. Emma likes apples. Nora was given her favorite fruit. The fruit was ", "apple", "pear", "preference"),
    ("A cat sat on the chair and a dog sat on the floor. The animal on the chair was the ", "A dog sat on the chair and a cat sat on the floor. The animal on the chair was the ", "cat", "dog", "role"),
    ("The sun was shining in the morning. It rained at night. When the sun was shining, it was ", "The sun was shining at night. It rained in the morning. When the sun was shining, it was ", "morning", "night", "time"),
    ("Ruby gave Finn a gift. Finn said thank you. The person who received the gift was ", "Finn gave Ruby a gift. Ruby said thank you. The person who received the gift was ", "Finn", "Ruby", "role"),
    ("The little bird could fly. The little fish could swim. The fish could ", "The little fish could fly. The little bird could swim. The fish could ", "swim", "fly", "counterfactual"),
];

fn score(model: &Model, prefix: &str, candidate: &str) -> f64 {
    let mut session = model.session();
    let mut next = model.predict(&mut session, START);
    for byte in prefix.bytes() {
        session.observe(&next, byte);
        next = model.predict(&mut session, u16::from(byte));
    }
    // Score a complete word including its following boundary; use mean log
    // probability to reduce length bias, never train or sample.
    let mut sum = 0.0;
    for byte in candidate.bytes().chain(std::iter::once(b' ')) {
        sum += f64::from(next[byte as usize].max(1e-30)).ln();
        session.observe(&next, byte);
        next = model.predict(&mut session, u16::from(byte));
    }
    sum / (candidate.len() + 1) as f64
}

pub(super) fn report(model: &Model) -> String {
    let mut correct = 0;
    let mut pairs = 0;
    let mut margin = 0.0;
    for &(a, b, first, second, _) in &PAIRS {
        let m1 = score(model, a, first) - score(model, a, second);
        let m2 = score(model, b, second) - score(model, b, first);
        correct += usize::from(m1 > 0.0) + usize::from(m2 > 0.0);
        pairs += usize::from(m1 > 0.0 && m2 > 0.0);
        margin += m1 + m2;
    }
    format!("{correct},{},{pairs},{},{:.6}", PAIRS.len() * 2, PAIRS.len(), margin / (PAIRS.len()*2) as f64)
}
