//! Reads the meshes and the skeleton of a USD text file (`.usda`).

use std::collections::BTreeMap;

use crate::attr::{AttrColumn, AttrDomain, semantic};
use super::parts::{hidden_backs, note_parts};
use super::{
    ImportedPart, SceneAsset, attach_face_slots, attach_polygon_corner_uvs, bind_as_read, mat4_det3, mat4_euler_deg, mat4_euler_xyz_deg, mat4_identity, mat4_inverse, mat4_mul, mat4_point,
    mat4_scale, mat4_translation,
};
use crate::rigging::Skeleton;
use crate::scene::Mesh;

type Mat4 = [f64; 16];

const DEEPEST: usize = 128;

struct Property<'a> {
    kind: &'a str,
    value: &'a str,
    /// What stands in parentheses after the value.
    about: &'a str,
}

/// One object of a file, with everything below it.
#[derive(Default)]
struct Prim<'a> {
    kind: &'a str,
    name: &'a str,
    /// The name to show, if it has letters that `name` can't have.
    label: Option<String>,
    properties: BTreeMap<&'a str, Property<'a>>,
    children: Vec<Prim<'a>>,
}

struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Reader<'a> {
    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }

    fn skip(&mut self) {
        while let Some(b) = self.peek() {
            if b == b'#' {
                self.at += self.text[self.at..].find('\n').unwrap_or(self.text.len() - self.at);
            } else if b.is_ascii_whitespace() || b == b';' || b == b',' {
                self.at += 1;
            } else {
                break;
            }
        }
    }

    fn word(&mut self) -> &'a str {
        let start = self.at;
        while self.peek().is_some_and(|b| b.is_ascii_alphanumeric() || b >= 0x80 || matches!(b, b'_' | b':' | b'.' | b'[' | b']' | b'-' | b'+')) {
            self.at += 1;
        }
        &self.text[start..self.at]
    }

    /// Moves past a text, a path or an address, to the end that belongs to its beginning.
    fn quoted(&mut self) -> Result<&'a str, String> {
        let rest = &self.text[self.at..];
        let mark = ["\"\"\"", "'''", "@@@", "\"", "'", "@", "<"].into_iter().find(|m| rest.starts_with(m)).ok_or("no text")?;
        let end = if mark == "<" { ">" } else { mark };
        let mut from = mark.len();
        loop {
            let length = rest[from..].find(end).ok_or("unterminated text in USD file")?;
            from += length + end.len();
            let escapes = rest[..from - end.len()].bytes().rev().take_while(|&b| b == b'\\').count();
            if escapes % 2 == 0 || mark == "<" || mark.starts_with('@') {
                break;
            }
        }
        self.at += from;
        Ok(&rest[mark.len()..from - end.len()])
    }

    /// Moves past a block in brackets and gives what is in it.
    fn block(&mut self) -> Result<&'a str, String> {
        let start = self.at;
        let mut depth = 0usize;
        while let Some(b) = self.peek() {
            match b {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth = depth.saturating_sub(1),
                b'"' | b'\'' | b'@' => {
                    self.quoted()?;
                    continue;
                }
                b'#' => {
                    self.skip();
                    continue;
                }
                _ => {}
            }
            self.at += 1;
            if depth == 0 {
                return Ok(&self.text[start + 1..self.at - 1]);
            }
        }
        Err("unexpected end of USD file".into())
    }

    fn value(&mut self) -> Result<&'a str, String> {
        let start = self.at;
        match self.peek() {
            Some(b'(' | b'[' | b'{') => self.block(),
            Some(b'"' | b'\'' | b'@' | b'<') => self.quoted(),
            _ => {
                self.word();
                Ok(&self.text[start..self.at])
            }
        }
    }

    /// Reads the objects and properties up to the end of the block.
    fn body(&mut self, prim: &mut Prim<'a>, depth: usize) -> Result<(), String> {
        if depth > DEEPEST {
            return Err("USD nesting depth exceeded".into());
        }
        loop {
            self.skip();
            match self.peek() {
                None => return if depth == 0 { Ok(()) } else { Err("unexpected end of USD file".into()) },
                Some(b'}') => {
                    self.at += 1;
                    return Ok(());
                }
                _ => {}
            }
            let start = self.at;
            match self.word() {
                "" => return Err(format!("no USD file, or a damaged one, at byte {start}")),
                specifier @ ("def" | "over" | "class") => {
                    self.skip();
                    let kind = self.word();
                    self.skip();
                    let mut child = Prim { kind, name: self.quoted()?, ..Prim::default() };
                    let mut active = true;
                    self.skip();
                    if self.peek() == Some(b'(') {
                        let about = self.block()?;
                        child.label = label_in(about);
                        active = !about.lines().any(|l| l.split_whitespace().eq(["active", "=", "false"]));
                        self.skip();
                    }
                    if self.peek() == Some(b'{') {
                        self.at += 1;
                        self.body(&mut child, depth + 1)?;
                    }
                    if active && specifier != "class" {
                        prim.children.push(child);
                    }
                }
                "variantSet" => {
                    self.skip();
                    self.quoted()?;
                    self.skip();
                    self.at += 1; // =
                    self.skip();
                    self.value()?;
                }
                first => self.property(first, prim)?,
            }
        }
    }

    fn property(&mut self, first: &'a str, prim: &mut Prim<'a>) -> Result<(), String> {
        let (mut kind, mut name) = ("", first);
        loop {
            self.take_blanks();
            match self.peek() {
                Some(b) if b.is_ascii_alphabetic() || b == b'_' || b >= 0x80 => (kind, name) = (name, self.word()),
                _ => break,
            }
        }
        let mut property = Property { kind, value: "", about: "" };
        if self.peek() == Some(b'=') {
            self.at += 1;
            self.skip();
            property.value = self.value()?;
            self.take_blanks();
        }
        if self.peek() == Some(b'(') {
            property.about = self.block()?;
        }
        prim.properties.insert(name, property);
        Ok(())
    }

    fn take_blanks(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.at += 1;
        }
    }
}

/// The `displayName` in what stands behind the name of an object.
fn label_in(about: &str) -> Option<String> {
    let line = about.lines().map(str::trim).find_map(|l| l.strip_prefix("displayName"))?;
    let text = line.trim_start().strip_prefix('=')?.trim_start();
    let text = Reader { text, at: 0 }.quoted().ok()?;
    Some(text.replace("\\\"", "\"").replace("\\\\", "\\"))
}

#[inline]
fn is_usd_num_byte(b: u8) -> bool {
    matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
}

fn numbers_seq(text: &str) -> Vec<f64> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = Vec::with_capacity(n / 6);
    let mut i = 0;
    while i < n {
        while i < n && !is_usd_num_byte(bytes[i]) {
            i += 1;
        }
        let start = i;
        while i < n && is_usd_num_byte(bytes[i]) {
            i += 1;
        }
        if i > start {
            if let Ok(v) = text[start..i].parse::<f64>() {
                out.push(v);
            }
        }
    }
    out
}

fn split_ascii_delimiters(text: &str, min_chunk: usize, is_tok: fn(u8) -> bool) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let chunks = (n / min_chunk).clamp(1, 32);
    let step = n / chunks;
    let mut ranges = Vec::with_capacity(chunks);
    let mut start = 0usize;
    for k in 1..chunks {
        let mut cut = (k * step).max(start);
        while cut < n && (bytes[cut] >= 0x80 || is_tok(bytes[cut])) {
            cut += 1;
        }
        if cut > start && cut < n {
            ranges.push((start, cut));
            start = cut;
        }
    }
    if start < n {
        ranges.push((start, n));
    }
    ranges
}

fn numbers(text: &str) -> Vec<f64> {
    if text.len() < 65_536 {
        return numbers_seq(text);
    }
    let ranges = split_ascii_delimiters(text, 32_768, is_usd_num_byte);
    if ranges.len() <= 1 {
        return numbers_seq(text);
    }
    let mut parts: Vec<Vec<f64>> = vec![Vec::new(); ranges.len()];
    let ptr = parts.as_mut_ptr() as usize;
    crate::pool::parallel_for(ranges.len(), 1, |beg, end| unsafe {
        let base = ptr as *mut Vec<f64>;
        for idx in beg..end {
            let (a, b) = ranges[idx];
            *base.add(idx) = numbers_seq(&text[a..b]);
        }
    });
    let total: usize = parts.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for part in parts {
        out.extend_from_slice(&part);
    }
    out
}

fn integers_seq(text: &str) -> Vec<i32> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = Vec::with_capacity(n / 4);
    let mut i = 0;
    while i < n {
        while i < n && !matches!(bytes[i], b'0'..=b'9' | b'-' | b'+') {
            i += 1;
        }
        if i >= n {
            break;
        }
        let start = i;
        let neg = if bytes[i] == b'-' {
            i += 1;
            true
        } else {
            if bytes[i] == b'+' {
                i += 1;
            }
            false
        };
        let digits_start = i;
        let mut val = 0i64;
        while i < n && bytes[i].is_ascii_digit() {
            val = val.saturating_mul(10).saturating_add((bytes[i] - b'0') as i64);
            i += 1;
        }
        // Fallback if token is float-formatted (e.g. `1.0` or `1e2`).
        if i < n && matches!(bytes[i], b'.' | b'e' | b'E') {
            while i < n && is_usd_num_byte(bytes[i]) {
                i += 1;
            }
            if let Ok(f) = text[start..i].parse::<f64>() {
                out.push(f as i32);
            }
        } else if i > digits_start {
            let signed = if neg { -val } else { val };
            out.push(signed.clamp(i32::MIN as i64, i32::MAX as i64) as i32);
        }
    }
    out
}

fn integers(text: &str) -> Vec<i32> {
    if text.len() < 65_536 {
        return integers_seq(text);
    }
    let ranges = split_ascii_delimiters(text, 32_768, is_usd_num_byte);
    if ranges.len() <= 1 {
        return integers_seq(text);
    }
    let mut parts: Vec<Vec<i32>> = vec![Vec::new(); ranges.len()];
    let ptr = parts.as_mut_ptr() as usize;
    crate::pool::parallel_for(ranges.len(), 1, |beg, end| unsafe {
        let base = ptr as *mut Vec<i32>;
        for idx in beg..end {
            let (a, b) = ranges[idx];
            *base.add(idx) = integers_seq(&text[a..b]);
        }
    });
    let total: usize = parts.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for part in parts {
        out.extend_from_slice(&part);
    }
    out
}

fn strings(text: &str) -> Vec<&str> {
    text.split('"').skip(1).step_by(2).collect()
}

impl Prim<'_> {
    /// The object at a path from here.
    fn find(&self, path: &str) -> Option<&Self> {
        path.split('/').filter(|part| !part.is_empty()).try_fold(self, |at, part| at.children.iter().find(|child| child.name == part))
    }

    /// The value of a property, or the first of its values over time.
    fn raw_value(&self, name: &str) -> Option<&str> {
        if let Some(p) = self.properties.get(name).filter(|p| !p.value.is_empty() && p.value != "None") {
            return Some(p.value);
        }
        let samples = self.properties.get(format!("{name}.timeSamples").as_str())?.value;
        let first = samples.split_once(':')?.1.trim_start();
        match first.as_bytes().first()? {
            b'[' | b'(' => Reader { text: first, at: 0 }.block().ok(),
            _ => first.split(',').next(),
        }
    }

    /// The value of a property, or the first of its values over time.
    fn values(&self, name: &str) -> Option<Vec<f64>> {
        self.raw_value(name).map(numbers)
    }

    /// Integer array property parsed directly from ASCII without `f64::from_str`.
    fn ints(&self, name: &str) -> Option<Vec<i32>> {
        self.raw_value(name).map(integers)
    }

    fn word(&self, name: &str) -> Option<&str> {
        self.properties.get(name).map(|p| p.value)
    }

    /// Where this is in its parent, and whether it leaves the place of the parent aside.
    fn placement(&self) -> (Mat4, bool) {
        let mut place = mat4_identity();
        let mut alone = false;
        for step in strings(self.word("xformOpOrder").unwrap_or("")) {
            if step == "!resetXformStack!" {
                (place, alone) = (mat4_identity(), true);
                continue;
            }
            let (name, inverted) = step.strip_prefix("!invert!").map_or((step, false), |n| (n, true));
            let Some(values) = self.values(name) else { continue };
            let Some(m) = transform_step(name.split(':').nth(1).unwrap_or(""), &values) else { continue };
            let m = if inverted { mat4_inverse(&m).unwrap_or_else(mat4_identity) } else { m };
            place = mat4_mul(&place, &m);
        }
        (place, alone)
    }

    fn material(&self) -> Option<&str> {
        self.word("material:binding").filter(|m| !m.is_empty())
    }
}

fn transform_step(kind: &str, v: &[f64]) -> Option<Mat4> {
    let three = || v.first_chunk::<3>().copied();
    let axis = |a: u8| usize::from(a - b'X');
    Some(match kind {
        "translate" => mat4_translation(three()?),
        "scale" => mat4_scale(three()?),
        "transform" => v.first_chunk::<16>().copied()?,
        "orient" => {
            let [w, x, y, z] = v.first_chunk::<4>().copied()?;
            let n = (w * w + x * x + y * y + z * z).sqrt();
            let (w, x, y, z) = if n > 0.0 { (w / n, x / n, y / n, z / n) } else { (1.0, 0.0, 0.0, 0.0) };
            [
                1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w), 0.0,
                2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w), 0.0,
                2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y), 0.0,
                0.0, 0.0, 0.0, 1.0,
            ]
        }
        _ => match kind.strip_prefix("rotate")?.as_bytes() {
            &[a @ b'X'..=b'Z'] => {
                let mut turn = [0.0; 3];
                turn[axis(a)] = *v.first()?;
                mat4_euler_xyz_deg(turn)
            }
            &[a @ b'X'..=b'Z', b @ b'X'..=b'Z', c @ b'X'..=b'Z'] => mat4_euler_deg(three()?, [axis(a), axis(b), axis(c)]),
            _ => return None,
        },
    })
}

#[derive(Default)]
struct Scene<'a> {
    points: Vec<[f32; 3]>,
    offsets: Vec<u32>,
    corners: Vec<u32>,
    uvs: Vec<[f32; 2]>,
    has_uvs: bool,
    slots: Vec<u32>,
    materials: Vec<&'a str>,
    /// Meshes that name no material.
    without_material: bool,
    name: Option<&'a str>,
    skeleton: Option<Skeleton>,
    /// The joints of the skeleton by their full names.
    joints: Vec<&'a str>,
    skins: Vec<Skin<'a>>,
    parts: Vec<ImportedPart>,
    /// Whether each of them says that only the fronts of its faces show.
    parts_hide_backs: Vec<bool>,
}

/// How joints move the points of one mesh.
struct Skin<'a> {
    first: usize,
    count: usize,
    /// The joints that the numbers mean, if those are not all of the skeleton.
    joints: Option<Vec<&'a str>>,
    indices: Vec<f64>,
    weights: Vec<f64>,
    per_point: usize,
    /// All points move alike.
    rigid: bool,
}

const NO_MATERIAL: u32 = u32::MAX;

impl<'a> Scene<'a> {
    fn slot(&mut self, material: Option<&'a str>) -> u32 {
        let Some(material) = material else { return NO_MATERIAL };
        let known = self.materials.iter().position(|m| *m == material);
        known.unwrap_or_else(|| {
            self.materials.push(material);
            self.materials.len() - 1
        }) as u32
    }

    fn visit(&mut self, prim: &'a Prim<'a>, above: &Mat4, stage: &Mat4, material: Option<&'a str>) {
        let (place, alone) = prim.placement();
        let world = mat4_mul(if alone { stage } else { above }, &place);
        let material = prim.material().or(material);
        match prim.kind {
            "Mesh" => self.add_mesh(prim, &world, material),
            "Skeleton" if self.skeleton.is_none() => {
                self.skeleton = read_skeleton(prim, &world);
                self.joints = strings(prim.word("joints").unwrap_or(""));
            }
            _ => {}
        }
        for child in &prim.children {
            self.visit(child, &world, stage, material);
        }
    }

    fn add_mesh(&mut self, prim: &'a Prim<'a>, world: &Mat4, material: Option<&'a str>) {
        let (Some(points), Some(counts), Some(indices)) =
            (prim.values("points"), prim.ints("faceVertexCounts"), prim.ints("faceVertexIndices"))
        else {
            return;
        };
        let first = self.points.len() as u32;
        let pt_chunks = points.as_chunks::<3>().0;
        self.points.reserve(pt_chunks.len());
        self.points.extend(pt_chunks.iter().map(|p| mat4_point(world, *p)));
        let count = self.points.len() - first as usize;
        let first_face = self.slots.len();
        self.name = self.name.or(Some(prim.name));

        if let (Some(indices), Some(weights)) = (prim.values("primvars:skel:jointIndices"), prim.values("primvars:skel:jointWeights")) {
            let about = prim.properties.get("primvars:skel:jointIndices").map_or("", |p| p.about);
            let size = about.split_once("elementSize").and_then(|(_, size)| numbers(size).first().copied()).unwrap_or(1.0);
            let joints = prim.word("skel:joints").map(strings).filter(|j| !j.is_empty());
            let rigid = strings(about).contains(&"constant");
            self.skins.push(Skin { first: first as usize, count, joints, indices, weights, per_point: (size as usize).max(1), rigid });
        }

        let own = self.slot(material);
        let mut slots = vec![own; counts.len()];
        for part in prim.children.iter().filter(|c| c.kind == "GeomSubset") {
            let (Some(material), Some(faces)) = (part.material(), part.ints("indices")) else { continue };
            let slot = self.slot(Some(material));
            for face in faces {
                if face >= 0 {
                    if let Some(s) = slots.get_mut(face as usize) {
                        *s = slot;
                    }
                }
            }
        }

        let uv = uv_reader(prim, counts.len(), indices.len(), count);
        if uv.is_some() && !self.has_uvs {
            self.has_uvs = true;
            self.uvs.resize(self.corners.len(), [0.0; 2]);
        }
        self.corners.reserve(indices.len());
        self.offsets.reserve(counts.len());
        self.slots.reserve(counts.len());
        if self.has_uvs {
            self.uvs.reserve(indices.len());
        }
        let flipped = (mat4_det3(world) < 0.0) != (prim.word("orientation") == Some("leftHanded"));
        let mut from = 0usize;
        for (face, &corners) in counts.iter().enumerate() {
            let corners = corners.max(0) as usize;
            let range = from..from.saturating_add(corners);
            from = range.end;
            let Some(polygon) = indices.get(range.clone()) else { break };
            if corners < 3 || polygon.iter().any(|&v| v < 0 || v as usize >= count) {
                continue;
            }
            if self.has_uvs {
                let mut add = |corner: usize| {
                    let v = indices[corner] as usize;
                    self.corners.push(first + v as u32);
                    self.uvs.push(uv.as_ref().map_or([0.0; 2], |uv| uv.at(face, corner, v)));
                };
                if flipped { range.rev().for_each(&mut add) } else { range.for_each(&mut add) }
            } else {
                let mut add = |corner: usize| {
                    let v = indices[corner] as usize;
                    self.corners.push(first + v as u32);
                };
                if flipped { range.rev().for_each(&mut add) } else { range.for_each(&mut add) }
            }
            self.offsets.push(self.corners.len() as u32);
            self.slots.push(slots[face]);
            self.without_material |= slots[face] == NO_MATERIAL;
        }
        self.parts.push(ImportedPart {
            name: prim.name.to_string(),
            vertices: first as usize..self.points.len(),
            faces: first_face..self.slots.len(),
        });
        self.parts_hide_backs.push(matches!(prim.word("doubleSided"), Some("0" | "false")));
    }
}

impl Scene<'_> {
    /// The four strongest joints of every point, by their numbers in the skeleton.
    fn attach_weights(&self, mesh: &mut Mesh) {
        let count = self.points.len();
        if self.skeleton.is_none() || self.skins.is_empty() || mesh.geom.vertex_count() != count {
            return;
        }
        let mut bones = vec![[0u16; 4]; count];
        let mut weights = vec![[0.0f32; 4]; count];
        for skin in &self.skins {
            // Precompute joint-index -> skeleton-bone-index lookup once per skin instead of O(B) scan per vertex.
            let joint_remap: Option<Vec<Option<u16>>> = skin.joints.as_ref().map(|joints| {
                joints
                    .iter()
                    .map(|name| self.joints.iter().position(|j| j == name).map(|idx| idx as u16))
                    .collect()
            });
            let skel_len = self.joints.len();
            for point in 0..skin.count {
                let from = if skin.rigid { 0 } else { point * skin.per_point };
                let places = from..from + skin.per_point;
                let (Some(joints), Some(strengths)) = (skin.indices.get(places.clone()), skin.weights.get(places)) else { break };
                let mut top_b = [0u16; 4];
                let mut top_w = [0.0f64; 4];
                let mut top_n = 0usize;
                for (&j, &w) in joints.iter().zip(strengths) {
                    if w <= 0.0 {
                        continue;
                    }
                    let ji = j as usize;
                    let bone = match &joint_remap {
                        Some(map) => match map.get(ji).copied().flatten() {
                            Some(b) => b,
                            None => continue,
                        },
                        None => {
                            if ji < skel_len { ji as u16 } else { continue }
                        }
                    };
                    if top_n < 4 || w > top_w[3] {
                        let mut pos = top_n.min(3);
                        if top_n < 4 {
                            top_n += 1;
                        }
                        while pos > 0 && w > top_w[pos - 1] {
                            top_w[pos] = top_w[pos - 1];
                            top_b[pos] = top_b[pos - 1];
                            pos -= 1;
                        }
                        top_w[pos] = w;
                        top_b[pos] = bone;
                    }
                }
                if top_n > 0 {
                    let sum: f64 = top_w[..top_n].iter().sum();
                    let inv = 1.0 / sum;
                    for k in 0..top_n {
                        bones[skin.first + point][k] = top_b[k];
                        weights[skin.first + point][k] = (top_w[k] * inv) as f32;
                    }
                }
            }
        }
        mesh.attrs.set_column(AttrDomain::Vertex, semantic::SKIN_INDICES4, AttrColumn::U16x4(bones));
        mesh.attrs.set_column(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4, AttrColumn::Vec4(weights));
    }
}

#[derive(Clone, Copy)]
enum UvMapping {
    FaceVarying,
    Vertex,
    Uniform,
}

struct UvReader {
    mapping: UvMapping,
    values: Vec<[f32; 2]>,
    index: Option<Vec<i32>>,
}

impl UvReader {
    #[inline(always)]
    fn at(&self, face: usize, corner: usize, vertex: usize) -> [f32; 2] {
        let raw = match self.mapping {
            UvMapping::FaceVarying => corner,
            UvMapping::Vertex => vertex,
            UvMapping::Uniform => face,
        };
        let at = match &self.index {
            Some(idx) => match idx.get(raw) {
                Some(&i) => i as usize,
                None => return [0.0; 2],
            },
            None => raw,
        };
        self.values.get(at).copied().unwrap_or_default()
    }
}

/// The texture coordinates of a mesh by face, corner and vertex.
fn uv_reader(prim: &Prim, faces: usize, corners: usize, vertices: usize) -> Option<UvReader> {
    let is_uv = |name: &str, p: &Property| name.starts_with("primvars:") && p.kind.starts_with("texCoord2") && !name.contains(".");
    let name = if prim.properties.contains_key("primvars:st") {
        "primvars:st"
    } else {
        prim.properties.iter().find(|(name, p)| is_uv(name, p)).map(|(name, _)| *name)?
    };
    let property = prim.properties.get(name)?;
    let values: Vec<[f32; 2]> = prim.values(name)?.as_chunks::<2>().0.iter().map(|uv| uv.map(|v| v as f32)).collect();
    let index = prim.ints(&format!("{name}:indices"));
    let length = index.as_ref().map_or(values.len(), Vec::len);
    let by = property.about.split_once("interpolation").and_then(|(_, a)| strings(a).first().copied());
    let mapping = match by {
        Some("faceVarying") if length == corners => UvMapping::FaceVarying,
        Some("vertex" | "varying") if length == vertices => UvMapping::Vertex,
        Some("uniform") if length == faces => UvMapping::Uniform,
        // Files that do not say how, or say it wrong.
        _ if length == vertices => UvMapping::Vertex,
        _ if length == corners => UvMapping::FaceVarying,
        _ => return None,
    };
    Some(UvReader { mapping, values, index })
}

fn read_skeleton(prim: &Prim, world: &Mat4) -> Option<Skeleton> {
    let joints = strings(prim.word("joints")?);
    if joints.is_empty() {
        return None;
    }
    let bind = prim.values("bindTransforms").unwrap_or_default();
    let head = |i: usize| bind.get(i * 16 + 12..i * 16 + 15).map_or([0.0; 3], |t| mat4_point(world, [t[0], t[1], t[2]]));
    let mut skeleton = Skeleton::new(prim.name);
    for (i, joint) in joints.iter().enumerate() {
        let (above, name) = joint.rsplit_once('/').map_or((None, *joint), |(above, name)| (Some(above), name));
        let parent = above.and_then(|a| joints[..i].iter().position(|j| *j == a));
        let at = head(i);
        let next = joints.iter().position(|j| j.strip_prefix(joint).is_some_and(|rest| rest.starts_with('/')));
        let tail = next.map(head).filter(|t| (0..3).any(|k| (t[k] - at[k]).abs() > 1e-6));
        let parent = parent.map(|p| p as u16);
        let tail = tail.unwrap_or_else(|| super::end_of_last_bone(&skeleton, parent, at));
        skeleton.add_bone(name, parent, at, tail, 0.0);
    }
    Some(skeleton)
}

/// Imports the meshes of a **USD text file** (`.usda`) as one, in meters and with Y up, and its first skeleton.
pub fn import_usda(src: &str) -> Result<SceneAsset, String> {
    let mut reader = Reader { text: src.trim_start_matches('\u{feff}'), at: 0 };
    reader.skip();
    let mut about = Prim::default();
    if reader.peek() == Some(b'(') {
        let settings = reader.block()?;
        // Notes without a name stand between the settings.
        let mut settings = Reader { text: settings, at: 0 };
        loop {
            settings.skip();
            match settings.peek() {
                None => break,
                Some(b'"' | b'\'') => {
                    settings.quoted()?;
                }
                _ => match settings.word() {
                    "" => settings.at += settings.text[settings.at..].chars().next().map_or(1, char::len_utf8),
                    name => settings.property(name, &mut about)?,
                },
            }
        }
    }
    let mut root = Prim::default();
    reader.body(&mut root, 0)?;

    // USD counts in centimeters if a file does not say.
    let meters = about.values("metersPerUnit").and_then(|v| v.first().copied()).filter(|m| *m > 0.0).unwrap_or(0.01);
    let turn = if about.word("upAxis") == Some("Z") { mat4_euler_xyz_deg([-90.0, 0.0, 0.0]) } else { mat4_identity() };
    let stage = mat4_mul(&mat4_scale([meters; 3]), &turn);
    let mut scene = Scene { offsets: vec![0], ..Scene::default() };
    for prim in &root.children {
        scene.visit(prim, &stage, &stage, None);
    }
    if scene.slots.is_empty() {
        return Err("there is no mesh in the file".into());
    }

    let mut mesh = Mesh::from_polygons(scene.name.unwrap_or("Mesh"), &scene.points, &scene.offsets, &scene.corners);
    if scene.has_uvs {
        attach_polygon_corner_uvs(&mut mesh, scene.points.len(), &scene.offsets, &scene.corners, &scene.uvs);
    }
    scene.attach_weights(&mut mesh);
    let mut names: Vec<String> = scene
        .materials
        .iter()
        .map(|m| root.find(m).and_then(|prim| prim.label.clone()).unwrap_or_else(|| m.rsplit('/').next().unwrap_or(m).to_string()))
        .collect();
    if scene.without_material && !names.is_empty() {
        names.push("Default".into());
    }
    let last = names.len().saturating_sub(1) as u32;
    let slots: Vec<u32> = scene.slots.into_iter().map(|s| s.min(last)).collect();
    mesh.hidden_backs = hidden_backs(&scene.parts, &scene.parts_hide_backs, &slots);
    attach_face_slots(&mut mesh, slots);
    mesh.material_names.clone_from(&names);
    bind_as_read(&mut mesh);
    note_parts(&mut mesh, scene.parts);
    Ok(SceneAsset { mesh, skeleton: scene.skeleton, material_names: names, pbr_textures: None })
}
