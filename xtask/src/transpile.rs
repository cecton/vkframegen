//! `cargo xtask transpile`: SPIR-V compute modules → rust-gpu shader sources.
//!
//! The reference blobs are DXBC-to-SPIR-V translations: one straight-line
//! `cs_main` over private `vec4` registers (`r#`), a constant buffer (`cb0`),
//! samplers (`s#`), sampled textures (`t#`), storage images (`u#`) and an
//! optional workgroup array (`g0`), with only flat if / if-else blocks and no
//! loops or phis. The generator scalarizes every vector operation and emits
//! the same operation per component, so the Rust source issues the same
//! arithmetic as the blob, minus its `NoContraction` decorations (left out
//! on purpose: contraction is what makes the rust-gpu build faster).
//! GLSL.std.450 instructions, selects, unsigned division, barriers and offset
//! sampling go through the one-instruction helpers of `shaders/fgi/src/ops.rs`.
//!
//! Single-use values are folded into the expression that consumes them, so
//! the output reads like the HLSL the blob came from; a value is bound to a
//! `let` when it is used several times, used in another block, or when a
//! later store or barrier would change what it reads.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;

use rspirv::dr::{self, Instruction, Operand};
use rspirv::spirv::{BuiltIn, Decoration, Dim, ExecutionMode, ImageOperands, Op, StorageClass};

type Id = u32;
type Result<T> = std::result::Result<T, String>;

/// Transpile every `<src>/*.spv` into `<dst>/<name>.rs`, then rustfmt them.
pub fn transpile(root: &Path, src: &Path, dst: &Path) -> Result<()> {
    let mut inputs: Vec<_> = match fs::read_dir(src) {
        Ok(entries) => entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "spv"))
            .collect(),
        // the reference blobs are gitignored: an absent directory means
        // `cargo xtask extract` has not run
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(format!("read {}: {e}", src.display())),
    };
    inputs.sort();
    if inputs.is_empty() {
        return Err(format!(
            "no .spv files in {}: run `cargo xtask extract` to produce the reference blobs",
            src.display()
        ));
    }
    let mut written = Vec::new();
    for path in inputs {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("bad file name {}", path.display()))?
            .to_owned();
        let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let module =
            dr::load_bytes(&bytes).map_err(|e| format!("parse {}: {e}", path.display()))?;
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .display()
            .to_string();
        let source = Transpiler::new(&module, &name)
            .and_then(|t| t.run(&rel))
            .map_err(|e| format!("{name}: {e}"))?;
        let out = dst.join(format!("{name}.rs"));
        fs::write(&out, source).map_err(|e| format!("write {}: {e}", out.display()))?;
        println!("{}", out.display());
        written.push(out);
    }
    let status = Command::new("rustfmt")
        .args(["--edition", "2024"])
        .args(&written)
        .status()
        .map_err(|e| format!("run rustfmt: {e}"))?;
    if !status.success() {
        return Err("rustfmt failed on the generated sources".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// module model

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Scalar {
    F32,
    U32,
    I32,
    Bool,
}

impl Scalar {
    fn rust(self) -> &'static str {
        match self {
            Scalar::F32 => "f32",
            Scalar::U32 => "u32",
            Scalar::I32 => "i32",
            Scalar::Bool => "bool",
        }
    }
}

#[derive(Clone, Debug)]
enum Type {
    Void,
    Scalar(Scalar),
    Vector(Scalar, u32),
    Array { elem: Id, len: Id },
    Struct(Vec<Id>),
    Pointer { pointee: Id },
    Image { sampled: u32 },
    Sampler,
    SampledImage,
    Function,
}

#[derive(Clone, Debug)]
enum Const {
    Scalar(Scalar, u32),
    Composite(Vec<Id>),
}

#[derive(Clone, Debug, PartialEq)]
enum VarKind {
    /// private `vec4` register
    Register,
    /// constant buffer: `[Vec4; len]`
    Uniform {
        binding: u32,
        len: u32,
    },
    Sampler {
        binding: u32,
    },
    Texture {
        binding: u32,
    },
    Storage {
        binding: u32,
    },
    /// built-in `uvec3` input
    Input(BuiltIn),
    /// workgroup `[u32; len]`
    Workgroup {
        len: u32,
    },
}

#[derive(Clone, Debug)]
struct Var {
    name: String,
    kind: VarKind,
}

/// Operator precedence of an emitted expression, loosest first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Prec {
    Cmp,
    BitAnd,
    Add,
    Mul,
    Cast,
    Unary,
    Atom,
}

/// One scalar component of an SSA value: a constant or the component of an
/// instruction result (forwarding instructions — extract, insert, construct,
/// shuffle — only alias their operands' components).
type Key = (Id, u32);

#[derive(Clone, Debug)]
struct Root {
    text: String,
    prec: Prec,
    ty: Scalar,
    /// variables whose current value the text reads
    deps: BTreeSet<Id>,
    /// cheap to repeat (name, field or literal)
    atom: bool,
    literal: Option<u32>,
    /// `Some((var, comp))` while the text is still a plain read of `var.comp`
    identity: Option<(Id, u32)>,
    remaining: u32,
    materialized: bool,
}

#[derive(Clone, Debug)]
enum Place {
    Var(Id),
    /// `cb0[i]` or `cb0[i].c`
    Uniform {
        text: String,
        scalar: bool,
    },
    /// `g0[index]`; the index text is filled in by the emitter
    Workgroup {
        var: Id,
        index: String,
    },
}

#[derive(Clone, Debug)]
enum Handle {
    Image(Id),
    Sampler(Id),
    SampledImage { image: Id, sampler: Id },
}

#[derive(Default, Clone)]
struct UseInfo {
    count: u32,
    blocks: BTreeSet<Id>,
}

struct Transpiler<'m> {
    name: String,
    types: HashMap<Id, Type>,
    consts: HashMap<Id, Const>,
    names: HashMap<Id, String>,
    vars: HashMap<Id, Var>,
    glsl: Id,
    local_size: [u32; 3],
    body: &'m dr::Function,

    /// component keys of every component-typed value
    comps: HashMap<Id, Vec<Key>>,
    /// (component type, component count) of every component-typed value
    shapes: HashMap<Id, (Scalar, u32)>,
    places: HashMap<Id, Place>,
    handles: HashMap<Id, Handle>,
    uses: HashMap<Key, UseInfo>,
    def_block: HashMap<Id, Id>,

    roots: HashMap<Key, Root>,
    /// roots still pending (not bound, uses left), in definition order
    pending: BTreeMap<u64, Key>,
    seq: u64,
    used_regs: BTreeSet<Id>,
    out: String,
    indent: usize,
}

fn lit_u32(op: &Operand) -> Result<u32> {
    match op {
        Operand::LiteralBit32(v) => Ok(*v),
        other => Err(format!("expected 32-bit literal, got {other:?}")),
    }
}

fn id(op: &Operand) -> Result<Id> {
    op.id_ref_any()
        .ok_or_else(|| format!("expected id, got {op:?}"))
}

fn result(inst: &Instruction) -> Result<Id> {
    inst.result_id
        .ok_or_else(|| format!("{:?} without result id", inst.class.opcode))
}

const SWIZZLE: [&str; 4] = ["x", "y", "z", "w"];

fn vec_ty(s: Scalar, n: u32) -> String {
    let prefix = match s {
        Scalar::F32 => "",
        Scalar::U32 => "U",
        Scalar::I32 => "I",
        Scalar::Bool => "B",
    };
    format!("{prefix}Vec{n}")
}

/// Ops computing a fresh value per component.
fn is_component_op(op: Op) -> bool {
    matches!(
        op,
        Op::FAdd
            | Op::FSub
            | Op::FMul
            | Op::FDiv
            | Op::FNegate
            | Op::IAdd
            | Op::ISub
            | Op::IMul
            | Op::UDiv
            | Op::UMod
            | Op::ShiftLeftLogical
            | Op::ShiftRightLogical
            | Op::ShiftRightArithmetic
            | Op::BitwiseAnd
            | Op::BitwiseOr
            | Op::BitwiseXor
            | Op::Not
            | Op::LogicalNot
            | Op::IEqual
            | Op::INotEqual
            | Op::ULessThan
            | Op::ULessThanEqual
            | Op::UGreaterThan
            | Op::UGreaterThanEqual
            | Op::SLessThan
            | Op::SGreaterThanEqual
            | Op::FOrdLessThan
            | Op::FOrdLessThanEqual
            | Op::FOrdGreaterThan
            | Op::FOrdGreaterThanEqual
            | Op::FOrdEqual
            | Op::FUnordNotEqual
            | Op::Select
            | Op::Bitcast
            | Op::ConvertSToF
            | Op::ConvertUToF
            | Op::ExtInst
    )
}

impl<'m> Transpiler<'m> {
    fn new(module: &'m dr::Module, name: &str) -> Result<Self> {
        let mut names = HashMap::new();
        for inst in &module.debug_names {
            if inst.class.opcode == Op::Name {
                names.insert(
                    id(&inst.operands[0])?,
                    inst.operands[1].unwrap_literal_string().to_owned(),
                );
            }
        }
        let glsl = module
            .ext_inst_imports
            .iter()
            .find(|i| matches!(i.operands.first(), Some(Operand::LiteralString(s)) if s == "GLSL.std.450"))
            .and_then(|i| i.result_id)
            .unwrap_or(0);

        let mut bindings = HashMap::new();
        let mut builtins = HashMap::new();
        for inst in &module.annotations {
            if inst.class.opcode != Op::Decorate {
                continue;
            }
            let target = id(&inst.operands[0])?;
            match inst.operands[1].unwrap_decoration() {
                Decoration::Binding => {
                    bindings.insert(target, lit_u32(&inst.operands[2])?);
                }
                Decoration::DescriptorSet if lit_u32(&inst.operands[2])? != 0 => {
                    return Err("only descriptor set 0 is supported".into());
                }
                Decoration::BuiltIn => {
                    builtins.insert(target, inst.operands[2].unwrap_built_in());
                }
                _ => {}
            }
        }

        let [entry] = module.entry_points.as_slice() else {
            return Err("expected exactly one entry point".into());
        };
        let entry_fn = id(&entry.operands[1])?;
        let mut local_size = None;
        for inst in &module.execution_modes {
            if inst.operands[1].unwrap_execution_mode() == ExecutionMode::LocalSize {
                local_size = Some([
                    lit_u32(&inst.operands[2])?,
                    lit_u32(&inst.operands[3])?,
                    lit_u32(&inst.operands[4])?,
                ]);
            }
        }
        let local_size = local_size.ok_or("no LocalSize execution mode")?;

        // the entry point only calls the translated body: `main() { cs_main(); }`
        let entry = module
            .functions
            .iter()
            .find(|f| f.def_id() == Some(entry_fn))
            .ok_or("entry function missing")?;
        let ops: Vec<Op> = entry
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .map(|i| i.class.opcode)
            .collect();
        if ops != [Op::FunctionCall, Op::Return] {
            return Err(format!("entry function is not a plain call: {ops:?}"));
        }
        let callee = id(&entry.blocks[0].instructions[0].operands[0])?;
        let body = module
            .functions
            .iter()
            .find(|f| f.def_id() == Some(callee))
            .ok_or("called body missing")?;
        if module.functions.len() != 2 || !body.parameters.is_empty() {
            return Err("expected exactly main + a parameterless body".into());
        }

        let mut t = Self {
            name: name.to_owned(),
            types: HashMap::new(),
            consts: HashMap::new(),
            names,
            vars: HashMap::new(),
            glsl,
            local_size,
            body,
            comps: HashMap::new(),
            shapes: HashMap::new(),
            places: HashMap::new(),
            handles: HashMap::new(),
            uses: HashMap::new(),
            def_block: HashMap::new(),
            roots: HashMap::new(),
            pending: BTreeMap::new(),
            seq: 0,
            used_regs: BTreeSet::new(),
            out: String::new(),
            indent: 1,
        };
        for inst in &module.types_global_values {
            t.global(inst, &bindings, &builtins)?;
        }
        Ok(t)
    }

    fn scalar_of(&self, ty: Id) -> Result<Scalar> {
        match self.types.get(&ty) {
            Some(Type::Scalar(s)) => Ok(*s),
            other => Err(format!("type %{ty} is not scalar: {other:?}")),
        }
    }

    /// (component type, component count) of a scalar or vector type
    fn shape_of(&self, ty: Id) -> Result<(Scalar, u32)> {
        match self.types.get(&ty) {
            Some(Type::Scalar(s)) => Ok((*s, 1)),
            Some(Type::Vector(s, n)) => Ok((*s, *n)),
            other => Err(format!("type %{ty} is not a scalar or vector: {other:?}")),
        }
    }

    fn const_u32(&self, c: Id) -> Result<u32> {
        match self.consts.get(&c) {
            Some(Const::Scalar(_, v)) => Ok(*v),
            other => Err(format!("%{c} is not a scalar constant: {other:?}")),
        }
    }

    fn global(
        &mut self,
        inst: &Instruction,
        bindings: &HashMap<Id, u32>,
        builtins: &HashMap<Id, BuiltIn>,
    ) -> Result<()> {
        let ops = &inst.operands;
        match inst.class.opcode {
            Op::TypeVoid => {
                self.types.insert(result(inst)?, Type::Void);
            }
            Op::TypeBool => {
                self.types.insert(result(inst)?, Type::Scalar(Scalar::Bool));
            }
            Op::TypeInt => {
                if lit_u32(&ops[0])? != 32 {
                    return Err("only 32-bit ints are supported".into());
                }
                let s = if lit_u32(&ops[1])? == 1 {
                    Scalar::I32
                } else {
                    Scalar::U32
                };
                self.types.insert(result(inst)?, Type::Scalar(s));
            }
            Op::TypeFloat => {
                if lit_u32(&ops[0])? != 32 {
                    return Err("only 32-bit floats are supported".into());
                }
                self.types.insert(result(inst)?, Type::Scalar(Scalar::F32));
            }
            Op::TypeVector => {
                let s = self.scalar_of(id(&ops[0])?)?;
                self.types
                    .insert(result(inst)?, Type::Vector(s, lit_u32(&ops[1])?));
            }
            Op::TypeArray => {
                self.types.insert(
                    result(inst)?,
                    Type::Array {
                        elem: id(&ops[0])?,
                        len: id(&ops[1])?,
                    },
                );
            }
            Op::TypeStruct => {
                let members = ops.iter().map(id).collect::<Result<_>>()?;
                self.types.insert(result(inst)?, Type::Struct(members));
            }
            Op::TypePointer => {
                self.types.insert(
                    result(inst)?,
                    Type::Pointer {
                        pointee: id(&ops[1])?,
                    },
                );
            }
            Op::TypeImage => {
                // sampled type, dim, depth, arrayed, ms, sampled, format
                if ops[1].unwrap_dim() != Dim::Dim2D
                    || lit_u32(&ops[3])? != 0
                    || lit_u32(&ops[4])? != 0
                    || self.scalar_of(id(&ops[0])?)? != Scalar::F32
                {
                    return Err(format!("unsupported image type {ops:?}"));
                }
                self.types.insert(
                    result(inst)?,
                    Type::Image {
                        sampled: lit_u32(&ops[5])?,
                    },
                );
            }
            Op::TypeSampler => {
                self.types.insert(result(inst)?, Type::Sampler);
            }
            Op::TypeSampledImage => {
                self.types.insert(result(inst)?, Type::SampledImage);
            }
            Op::TypeFunction => {
                self.types.insert(result(inst)?, Type::Function);
            }
            Op::Constant => {
                let ty = inst.result_type.ok_or("constant without type")?;
                let s = self.scalar_of(ty)?;
                self.consts
                    .insert(result(inst)?, Const::Scalar(s, lit_u32(&ops[0])?));
            }
            Op::ConstantTrue | Op::ConstantFalse => {
                let v = (inst.class.opcode == Op::ConstantTrue) as u32;
                self.consts
                    .insert(result(inst)?, Const::Scalar(Scalar::Bool, v));
            }
            Op::ConstantComposite => {
                let parts = ops.iter().map(id).collect::<Result<_>>()?;
                self.consts.insert(result(inst)?, Const::Composite(parts));
            }
            Op::Variable => self.variable(inst, bindings, builtins)?,
            other => {
                if inst.result_id.is_some() {
                    return Err(format!("unsupported global instruction {other:?}"));
                }
            }
        }
        Ok(())
    }

    fn variable(
        &mut self,
        inst: &Instruction,
        bindings: &HashMap<Id, u32>,
        builtins: &HashMap<Id, BuiltIn>,
    ) -> Result<()> {
        let vid = result(inst)?;
        let class = inst.operands[0].unwrap_storage_class();
        let ptr = inst.result_type.ok_or("variable without type")?;
        let Some(Type::Pointer { pointee }) = self.types.get(&ptr).cloned() else {
            return Err(format!("variable %{vid} type is not a pointer"));
        };
        let name = self
            .names
            .get(&vid)
            .cloned()
            .unwrap_or_else(|| format!("var{vid}"));
        let binding = || {
            bindings
                .get(&vid)
                .copied()
                .ok_or(format!("{name} has no binding"))
        };
        let kind = match (class, self.types.get(&pointee).cloned()) {
            (StorageClass::Private, Some(Type::Vector(Scalar::F32, 4))) => VarKind::Register,
            (StorageClass::Uniform, Some(Type::Struct(members))) => {
                let [arr] = members.as_slice() else {
                    return Err(format!("{name}: constant buffer is not a single array"));
                };
                let Some(Type::Array { elem, len }) = self.types.get(arr).cloned() else {
                    return Err(format!("{name}: constant buffer member is not an array"));
                };
                if !matches!(self.types.get(&elem), Some(Type::Vector(Scalar::F32, 4))) {
                    return Err(format!("{name}: constant buffer is not vec4[]"));
                }
                VarKind::Uniform {
                    binding: binding()?,
                    len: self.const_u32(len)?,
                }
            }
            (StorageClass::UniformConstant, Some(Type::Sampler)) => VarKind::Sampler {
                binding: binding()?,
            },
            (StorageClass::UniformConstant, Some(Type::Image { sampled: 1 })) => VarKind::Texture {
                binding: binding()?,
            },
            (StorageClass::UniformConstant, Some(Type::Image { sampled: 2 })) => VarKind::Storage {
                binding: binding()?,
            },
            (StorageClass::Input, Some(Type::Vector(Scalar::U32, 3))) => VarKind::Input(
                *builtins
                    .get(&vid)
                    .ok_or(format!("{name}: input is not a built-in"))?,
            ),
            (StorageClass::Workgroup, Some(Type::Array { elem, len })) => {
                if !matches!(self.types.get(&elem), Some(Type::Scalar(Scalar::U32))) {
                    return Err(format!("{name}: workgroup array is not uint[]"));
                }
                VarKind::Workgroup {
                    len: self.const_u32(len)?,
                }
            }
            (class, ty) => return Err(format!("unsupported variable {name}: {class:?} {ty:?}")),
        };
        self.vars.insert(vid, Var { name, kind });
        Ok(())
    }

    // -----------------------------------------------------------------------
    // pass 1: component aliasing and use counting

    fn keys(&mut self, v: Id) -> Result<Vec<Key>> {
        if let Some(k) = self.comps.get(&v) {
            return Ok(k.clone());
        }
        // constants are their own roots; composites flatten
        let keys = match self.consts.get(&v).cloned() {
            Some(Const::Scalar(..)) => vec![(v, 0)],
            Some(Const::Composite(parts)) => {
                let mut keys = Vec::new();
                for p in parts {
                    keys.extend(self.keys(p)?);
                }
                keys
            }
            None => return Err(format!("%{v} used before definition or not a value")),
        };
        self.comps.insert(v, keys.clone());
        Ok(keys)
    }

    fn define_roots(&mut self, inst: &Instruction, block: Id) -> Result<()> {
        let rid = result(inst)?;
        let shape = self.shape_of(inst.result_type.ok_or("value without type")?)?;
        self.shapes.insert(rid, shape);
        self.comps
            .insert(rid, (0..shape.1).map(|c| (rid, c)).collect());
        self.def_block.insert(rid, block);
        Ok(())
    }

    fn alias(&mut self, inst: &Instruction, keys: Vec<Key>) -> Result<()> {
        let rid = result(inst)?;
        let shape = self.shape_of(inst.result_type.ok_or("value without type")?)?;
        if keys.len() != shape.1 as usize {
            return Err(format!(
                "{:?} yields {} components for a {}-wide type",
                inst.class.opcode,
                keys.len(),
                shape.1
            ));
        }
        self.shapes.insert(rid, shape);
        self.comps.insert(rid, keys);
        Ok(())
    }

    /// Operand components an instruction consumes, with multiplicity, laid
    /// out operand-major (`[a.x a.y .. b.x b.y ..]`) for component ops.
    fn consumed(&mut self, inst: &Instruction) -> Result<Vec<Key>> {
        let ops = &inst.operands;
        let width = match inst.result_type {
            Some(ty) => self.shape_of(ty).map_or(0, |s| s.1),
            None => 0,
        };
        let op = inst.class.opcode;
        let mut k = Vec::new();
        match op {
            Op::Store => k = self.keys(id(&ops[1])?)?,
            Op::AccessChain => {
                if let Some(Place::Workgroup { .. }) = self.places.get(&result(inst)?) {
                    k = self.keys(id(&ops[1])?)?;
                }
            }
            Op::Select => {
                let cond = self.keys(id(&ops[0])?)?;
                if cond.len() == 1 {
                    k = vec![cond[0]; width as usize];
                } else {
                    k = cond;
                }
                k.extend(self.keys(id(&ops[1])?)?);
                k.extend(self.keys(id(&ops[2])?)?);
            }
            Op::ExtInst => {
                for o in &ops[2..] {
                    k.extend(self.keys(id(o)?)?);
                }
            }
            Op::ImageSampleExplicitLod => {
                k = self.keys(id(&ops[1])?)?;
                k.extend(self.keys(id(&ops[3])?)?);
            }
            Op::ImageQuerySizeLod => k = self.keys(id(&ops[1])?)?,
            Op::ImageWrite => {
                k = self.keys(id(&ops[1])?)?;
                k.extend(self.keys(id(&ops[2])?)?);
            }
            Op::BranchConditional => k = self.keys(id(&ops[0])?)?,
            _ if is_component_op(op) => {
                for o in ops {
                    k.extend(self.keys(id(o)?)?);
                }
            }
            _ => {}
        }
        Ok(k)
    }

    /// Pass 1 bookkeeping for one instruction: aliases, places, handles.
    fn shape_pass(&mut self, inst: &Instruction, block: Id) -> Result<()> {
        let ops = &inst.operands;
        match inst.class.opcode {
            Op::Load => {
                let ptr = id(&ops[0])?;
                let rid = result(inst)?;
                match self.places.get(&ptr).cloned() {
                    Some(Place::Var(v)) => match self.vars[&v].kind {
                        VarKind::Texture { .. } | VarKind::Storage { .. } => {
                            self.handles.insert(rid, Handle::Image(v));
                        }
                        VarKind::Sampler { .. } => {
                            self.handles.insert(rid, Handle::Sampler(v));
                        }
                        _ => self.define_roots(inst, block)?,
                    },
                    Some(_) => self.define_roots(inst, block)?,
                    None => return Err(format!("load through unknown pointer %{ptr}")),
                }
            }
            Op::AccessChain => {
                let base = id(&ops[0])?;
                let rid = result(inst)?;
                let place = match self.places.get(&base).cloned() {
                    Some(Place::Var(v)) => match self.vars[&v].kind {
                        VarKind::Uniform { .. } => {
                            if ops.len() != 3 || self.const_u32(id(&ops[1])?)? != 0 {
                                return Err("unsupported constant buffer access".into());
                            }
                            let i = self.const_u32(id(&ops[2])?)?;
                            Place::Uniform {
                                text: format!("{}[{i}]", self.vars[&v].name),
                                scalar: false,
                            }
                        }
                        VarKind::Workgroup { .. } if ops.len() == 2 => Place::Workgroup {
                            var: v,
                            index: String::new(),
                        },
                        _ => {
                            return Err(format!(
                                "unsupported access chain into {}",
                                self.vars[&v].name
                            ));
                        }
                    },
                    Some(Place::Uniform {
                        text,
                        scalar: false,
                    }) if ops.len() == 2 => {
                        let c = self.const_u32(id(&ops[1])?)?;
                        Place::Uniform {
                            text: format!("{text}.{}", SWIZZLE[c as usize]),
                            scalar: true,
                        }
                    }
                    other => return Err(format!("unsupported access chain base {other:?}")),
                };
                self.places.insert(rid, place);
            }
            Op::SampledImage => {
                let Some(Handle::Image(image)) = self.handles.get(&id(&ops[0])?).cloned() else {
                    return Err("sampled image without image".into());
                };
                let Some(Handle::Sampler(sampler)) = self.handles.get(&id(&ops[1])?).cloned()
                else {
                    return Err("sampled image without sampler".into());
                };
                self.handles
                    .insert(result(inst)?, Handle::SampledImage { image, sampler });
            }
            Op::CompositeExtract => {
                if ops.len() != 2 {
                    return Err("nested composite extract".into());
                }
                let keys = self.keys(id(&ops[0])?)?;
                let k = *keys
                    .get(lit_u32(&ops[1])? as usize)
                    .ok_or("extract out of range")?;
                self.alias(inst, vec![k])?;
            }
            Op::CompositeInsert => {
                let part = self.keys(id(&ops[0])?)?;
                let mut keys = self.keys(id(&ops[1])?)?;
                if ops.len() != 3 || part.len() != 1 {
                    return Err("unsupported composite insert".into());
                }
                *keys
                    .get_mut(lit_u32(&ops[2])? as usize)
                    .ok_or("insert out of range")? = part[0];
                self.alias(inst, keys)?;
            }
            Op::CompositeConstruct => {
                let mut keys = Vec::new();
                for op in ops {
                    keys.extend(self.keys(id(op)?)?);
                }
                self.alias(inst, keys)?;
            }
            Op::VectorShuffle => {
                let mut src = self.keys(id(&ops[0])?)?;
                src.extend(self.keys(id(&ops[1])?)?);
                let mut keys = Vec::new();
                for op in &ops[2..] {
                    // 0xffffffff = undefined component: any value is valid
                    keys.push(*src.get(lit_u32(op)? as usize).unwrap_or(&src[0]));
                }
                self.alias(inst, keys)?;
            }
            Op::ImageQueryLevels | Op::ImageQuerySizeLod | Op::ImageSampleExplicitLod => {
                self.define_roots(inst, block)?
            }
            op if is_component_op(op) => self.define_roots(inst, block)?,
            Op::Store
            | Op::ImageWrite
            | Op::ControlBarrier
            | Op::SelectionMerge
            | Op::Branch
            | Op::BranchConditional
            | Op::Return => {}
            other => return Err(format!("unsupported instruction {other:?}")),
        }
        Ok(())
    }

    fn analyze(&mut self) -> Result<()> {
        for vid in self.vars.keys() {
            self.places.insert(*vid, Place::Var(*vid));
        }
        let body = self.body;
        for block in &body.blocks {
            let label = block.label_id().ok_or("block without label")?;
            for inst in &block.instructions {
                self.shape_pass(inst, label)?;
                for key in self.consumed(inst)? {
                    let info = self.uses.entry(key).or_default();
                    info.count += 1;
                    info.blocks.insert(label);
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // pass 2: emission

    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn literal(ty: Scalar, bits: u32) -> (String, Prec) {
        match ty {
            Scalar::F32 => {
                let f = f32::from_bits(bits);
                if f.is_finite() {
                    let s = format!("{f:?}");
                    let prec = if s.starts_with('-') {
                        Prec::Unary
                    } else {
                        Prec::Atom
                    };
                    (s, prec)
                } else {
                    (format!("f32::from_bits({bits:#010x})"), Prec::Atom)
                }
            }
            Scalar::U32 if bits < 0x10000 => (bits.to_string(), Prec::Atom),
            Scalar::U32 => (format!("{bits:#010x}"), Prec::Atom),
            Scalar::I32 => {
                let v = bits as i32;
                (v.to_string(), if v < 0 { Prec::Unary } else { Prec::Atom })
            }
            Scalar::Bool => ((bits != 0).to_string(), Prec::Atom),
        }
    }

    /// Consume one use of a component.
    fn take(&mut self, key: Key) -> Result<Root> {
        if let Some(Const::Scalar(ty, bits)) = self.consts.get(&key.0).cloned() {
            let (text, prec) = Self::literal(ty, bits);
            return Ok(Root {
                text,
                prec,
                ty,
                deps: BTreeSet::new(),
                atom: true,
                literal: Some(bits),
                identity: None,
                remaining: u32::MAX,
                materialized: true,
            });
        }
        let root = self
            .roots
            .get_mut(&key)
            .ok_or_else(|| format!("component %{}.{} not defined", key.0, key.1))?;
        root.remaining = root.remaining.checked_sub(1).ok_or("use count underflow")?;
        let r = root.clone();
        if r.remaining == 0 {
            self.pending.retain(|_, k| *k != key);
        }
        Ok(r)
    }

    fn take_all(&mut self, v: Id) -> Result<Vec<Root>> {
        let keys = self.keys(v)?;
        keys.into_iter().map(|k| self.take(k)).collect()
    }

    fn var_name(&self, v: Id) -> String {
        self.vars[&v].name.clone()
    }

    fn root_name(&self, key: Key) -> String {
        let width = self.shapes.get(&key.0).map_or(1, |s| s.1);
        if width == 1 {
            format!("v{}", key.0)
        } else {
            format!("v{}_{}", key.0, SWIZZLE[key.1 as usize])
        }
    }

    /// Bind a pending component to a `let` at the current position.
    fn materialize(&mut self, key: Key) {
        let name = self.root_name(key);
        let Some(root) = self.roots.get_mut(&key) else {
            return;
        };
        if root.materialized {
            return;
        }
        let stmt = format!("let {name}: {} = {};", root.ty.rust(), root.text);
        root.text = name;
        root.prec = Prec::Atom;
        root.deps.clear();
        root.atom = true;
        root.identity = None;
        root.materialized = true;
        self.pending.retain(|_, k| *k != key);
        self.line(&stmt);
    }

    /// Before `var` changes: bind every pending value that reads it.
    fn hazard(&mut self, var: Id) {
        let keys: Vec<Key> = self
            .pending
            .values()
            .copied()
            .filter(|k| self.roots[k].deps.contains(&var))
            .collect();
        for k in keys {
            self.materialize(k);
        }
    }

    /// Register a freshly computed component: fold it into its consumer
    /// when that is safe, bind it to a `let` otherwise.
    fn define(&mut self, key: Key, mut root: Root) {
        let info = self.uses.get(&key).cloned().unwrap_or_default();
        if info.count == 0 {
            return;
        }
        let def_block = self.def_block[&key.0];
        root.remaining = info.count;
        root.materialized = false;
        let cross = info.blocks.iter().any(|b| *b != def_block);
        let inline = if cross {
            root.atom && root.deps.is_empty()
        } else {
            info.count == 1 || root.atom
        };
        self.roots.insert(key, root);
        if inline {
            self.seq += 1;
            self.pending.insert(self.seq, key);
        } else {
            self.materialize(key);
        }
    }

    fn computed(text: String, prec: Prec, ty: Scalar, deps: BTreeSet<Id>) -> Root {
        Root {
            text,
            prec,
            ty,
            deps,
            atom: false,
            literal: None,
            identity: None,
            remaining: 0,
            materialized: false,
        }
    }

    /// `r` as an operand needing at least `min` precedence; casts get
    /// parentheses everywhere but under another `as`.
    fn operand(r: &Root, min: Prec) -> String {
        let neg = min == Prec::Unary && r.text.starts_with('-');
        if r.prec < min || (r.prec == Prec::Cast && min != Prec::Cast) || neg {
            format!("({})", r.text)
        } else {
            r.text.clone()
        }
    }

    /// `r` reinterpreted or converted to `to` with `as` (ints only).
    fn cast(r: &Root, to: Scalar) -> Root {
        if r.ty == to {
            return r.clone();
        }
        let mut out = r.clone();
        out.ty = to;
        out.identity = None;
        if let Some(bits) = r.literal {
            let (text, prec) = Self::literal(to, bits);
            out.text = text;
            out.prec = prec;
            return out;
        }
        out.text = format!("{} as {}", Self::operand(r, Prec::Cast), to.rust());
        out.prec = Prec::Cast;
        out.atom = false;
        out
    }

    /// method-call receiver: literals get a type suffix, the rest parens
    fn receiver(r: &Root) -> String {
        if r.literal.is_some() && !r.text.contains('(') {
            if r.prec == Prec::Atom {
                format!("{}{}", r.text, r.ty.rust())
            } else {
                format!("({}{})", r.text, r.ty.rust())
            }
        } else if r.prec < Prec::Atom {
            format!("({})", r.text)
        } else {
            r.text.clone()
        }
    }

    fn union(a: &Root, b: &Root) -> BTreeSet<Id> {
        a.deps.union(&b.deps).copied().collect()
    }

    fn next(p: Prec) -> Prec {
        match p {
            Prec::Cmp => Prec::BitAnd,
            Prec::BitAnd => Prec::Add,
            Prec::Add => Prec::Mul,
            Prec::Mul => Prec::Cast,
            Prec::Cast => Prec::Unary,
            Prec::Unary | Prec::Atom => Prec::Atom,
        }
    }

    /// Left-associative binary operator; comparisons do not chain.
    fn binary(a: &Root, b: &Root, op: &str, prec: Prec, ty: Scalar) -> Root {
        let (lmin, rmin) = if prec == Prec::Cmp {
            (Prec::BitAnd, Prec::BitAnd)
        } else {
            (prec, Self::next(prec))
        };
        let side = |r: &Root, min| {
            if r.prec == Prec::Cast {
                format!("({})", r.text)
            } else {
                Self::operand(r, min)
            }
        };
        Self::computed(
            format!("{} {op} {}", side(a, lmin), side(b, rmin)),
            prec,
            ty,
            Self::union(a, b),
        )
    }

    fn method(recv: &Root, name: &str, args: &[&Root], ty: Scalar) -> Root {
        let mut deps = recv.deps.clone();
        let args: Vec<String> = args
            .iter()
            .map(|a| {
                deps.extend(a.deps.iter().copied());
                a.text.clone()
            })
            .collect();
        Self::computed(
            format!("{}.{name}({})", Self::receiver(recv), args.join(", ")),
            Prec::Atom,
            ty,
            deps,
        )
    }

    fn call(name: &str, args: &[Root], ty: Scalar) -> Root {
        let mut deps = BTreeSet::new();
        let args: Vec<String> = args
            .iter()
            .map(|a| {
                deps.extend(a.deps.iter().copied());
                a.text.clone()
            })
            .collect();
        Self::computed(format!("{name}({})", args.join(", ")), Prec::Atom, ty, deps)
    }

    fn vector_text(roots: &[Root], ty: Scalar) -> String {
        let parts: Vec<&str> = roots.iter().map(|r| r.text.as_str()).collect();
        format!(
            "{}::new({})",
            vec_ty(ty, roots.len() as u32),
            parts.join(", ")
        )
    }

    /// One component of a per-component instruction.
    fn component(&self, inst: &Instruction, ty: Scalar, operands: &[Root]) -> Result<Root> {
        let op = inst.class.opcode;
        let r = match op {
            Op::FAdd => Self::binary(&operands[0], &operands[1], "+", Prec::Add, ty),
            Op::FSub => Self::binary(&operands[0], &operands[1], "-", Prec::Add, ty),
            Op::FMul => Self::binary(&operands[0], &operands[1], "*", Prec::Mul, ty),
            Op::FDiv => Self::binary(&operands[0], &operands[1], "/", Prec::Mul, ty),
            Op::FNegate => {
                let a = &operands[0];
                Self::computed(
                    format!("-{}", Self::operand(a, Prec::Unary)),
                    Prec::Unary,
                    ty,
                    a.deps.clone(),
                )
            }
            Op::IAdd | Op::IMul | Op::ISub => {
                let (mut a, mut b) = (Self::cast(&operands[0], ty), Self::cast(&operands[1], ty));
                // keep a literal out of the receiver where the op commutes
                if a.literal.is_some() && b.literal.is_none() && op != Op::ISub {
                    std::mem::swap(&mut a, &mut b);
                }
                let name = match op {
                    Op::IAdd => "wrapping_add",
                    Op::IMul => "wrapping_mul",
                    _ => "wrapping_sub",
                };
                Self::method(&a, name, &[&b], ty)
            }
            Op::UDiv | Op::UMod => {
                let a = Self::cast(&operands[0], Scalar::U32);
                let b = Self::cast(&operands[1], Scalar::U32);
                let f = if op == Op::UDiv { "udiv" } else { "umod" };
                Self::cast(&Self::call(f, &[a, b], Scalar::U32), ty)
            }
            Op::ShiftLeftLogical | Op::ShiftRightLogical | Op::ShiftRightArithmetic => {
                let work = match op {
                    Op::ShiftLeftLogical => ty,
                    Op::ShiftRightLogical => Scalar::U32,
                    _ => Scalar::I32,
                };
                let a = Self::cast(&operands[0], work);
                let b = Self::cast(&operands[1], Scalar::U32);
                let name = if op == Op::ShiftLeftLogical {
                    "wrapping_shl"
                } else {
                    "wrapping_shr"
                };
                Self::cast(&Self::method(&a, name, &[&b], work), ty)
            }
            Op::BitwiseAnd | Op::BitwiseOr | Op::BitwiseXor => {
                let (a, b) = (Self::cast(&operands[0], ty), Self::cast(&operands[1], ty));
                let sym = match op {
                    Op::BitwiseAnd => "&",
                    Op::BitwiseOr => "|",
                    _ => "^",
                };
                Self::binary(&a, &b, sym, Prec::BitAnd, ty)
            }
            Op::Not | Op::LogicalNot => {
                let a = Self::cast(&operands[0], ty);
                Self::computed(
                    format!("!{}", Self::operand(&a, Prec::Unary)),
                    Prec::Unary,
                    ty,
                    a.deps.clone(),
                )
            }
            Op::IEqual
            | Op::INotEqual
            | Op::ULessThan
            | Op::ULessThanEqual
            | Op::UGreaterThan
            | Op::UGreaterThanEqual
            | Op::SLessThan
            | Op::SGreaterThanEqual => {
                let work = if matches!(op, Op::SLessThan | Op::SGreaterThanEqual) {
                    Scalar::I32
                } else {
                    Scalar::U32
                };
                let (a, b) = (
                    Self::cast(&operands[0], work),
                    Self::cast(&operands[1], work),
                );
                let sym = match op {
                    Op::IEqual => "==",
                    Op::INotEqual => "!=",
                    Op::ULessThan | Op::SLessThan => "<",
                    Op::ULessThanEqual => "<=",
                    Op::UGreaterThan => ">",
                    _ => ">=",
                };
                Self::binary(&a, &b, sym, Prec::Cmp, Scalar::Bool)
            }
            Op::FOrdLessThan
            | Op::FOrdLessThanEqual
            | Op::FOrdGreaterThan
            | Op::FOrdGreaterThanEqual
            | Op::FOrdEqual
            | Op::FUnordNotEqual => {
                let sym = match op {
                    Op::FOrdLessThan => "<",
                    Op::FOrdLessThanEqual => "<=",
                    Op::FOrdGreaterThan => ">",
                    Op::FOrdGreaterThanEqual => ">=",
                    Op::FOrdEqual => "==",
                    _ => "!=",
                };
                Self::binary(&operands[0], &operands[1], sym, Prec::Cmp, Scalar::Bool)
            }
            Op::Select => {
                let mut args = operands.to_vec();
                // two literal arms: suffix them so the generic helper's type is known
                if args[1].literal.is_some() && args[2].literal.is_some() {
                    for a in &mut args[1..] {
                        a.text = Self::receiver(a);
                    }
                }
                Self::call("select", &args, ty)
            }
            Op::Bitcast => {
                let a = &operands[0];
                match (a.ty, ty) {
                    (from, to) if from == to => a.clone(),
                    (Scalar::U32 | Scalar::I32, Scalar::F32)
                    | (Scalar::F32, Scalar::U32 | Scalar::I32)
                        if a.literal.is_some() =>
                    {
                        let bits = a.literal.unwrap_or_default();
                        let (text, prec) = Self::literal(ty, bits);
                        Root {
                            text,
                            prec,
                            ty,
                            literal: Some(bits),
                            atom: true,
                            identity: None,
                            ..a.clone()
                        }
                    }
                    (Scalar::U32 | Scalar::I32, Scalar::F32) => {
                        Self::call("f32::from_bits", &[Self::cast(a, Scalar::U32)], ty)
                    }
                    (Scalar::F32, Scalar::U32 | Scalar::I32) => {
                        Self::cast(&Self::method(a, "to_bits", &[], Scalar::U32), ty)
                    }
                    (Scalar::U32 | Scalar::I32, Scalar::U32 | Scalar::I32) => Self::cast(a, ty),
                    (from, to) => return Err(format!("unsupported bitcast {from:?} -> {to:?}")),
                }
            }
            Op::ConvertSToF | Op::ConvertUToF => {
                let from = if op == Op::ConvertSToF {
                    Scalar::I32
                } else {
                    Scalar::U32
                };
                let a = Self::cast(&operands[0], from);
                Self::computed(
                    format!("{} as f32", Self::operand(&a, Prec::Cast)),
                    Prec::Cast,
                    ty,
                    a.deps.clone(),
                )
            }
            Op::ExtInst => {
                if id(&inst.operands[0])? != self.glsl {
                    return Err("only GLSL.std.450 extended instructions are supported".into());
                }
                let name = match inst.operands[1].unwrap_literal_ext_inst_integer() {
                    4 => "fabs",
                    29 => "exp2",
                    30 => "log2",
                    50 => "fma",
                    79 => "nmin",
                    80 => "nmax",
                    n => return Err(format!("unsupported GLSL.std.450 instruction {n}")),
                };
                Self::call(name, operands, ty)
            }
            other => return Err(format!("not a component instruction: {other:?}")),
        };
        Ok(r)
    }

    fn emit_load(&mut self, inst: &Instruction) -> Result<()> {
        let rid = result(inst)?;
        if self.handles.contains_key(&rid) {
            return Ok(());
        }
        let (ty, width) = self.shapes[&rid];
        match self.places.get(&id(&inst.operands[0])?).cloned() {
            Some(Place::Var(v)) => {
                let name = self.var_name(v);
                let register = match self.vars[&v].kind {
                    VarKind::Register => {
                        self.used_regs.insert(v);
                        true
                    }
                    VarKind::Input(_) => false,
                    ref k => return Err(format!("unsupported load from {name}: {k:?}")),
                };
                for c in 0..width {
                    let mut root = Self::computed(
                        format!("{name}.{}", SWIZZLE[c as usize]),
                        Prec::Atom,
                        ty,
                        BTreeSet::new(),
                    );
                    root.atom = true;
                    if register {
                        root.deps.insert(v);
                        root.identity = Some((v, c));
                    }
                    self.define((rid, c), root);
                }
            }
            Some(Place::Uniform { text, scalar }) => {
                for c in 0..width {
                    let text = if scalar {
                        text.clone()
                    } else {
                        format!("{text}.{}", SWIZZLE[c as usize])
                    };
                    let mut root = Self::computed(text, Prec::Atom, ty, BTreeSet::new());
                    root.atom = true;
                    self.define((rid, c), root);
                }
            }
            Some(Place::Workgroup { var, index }) => {
                let name = self.var_name(var);
                let read = Self::computed(
                    format!("unsafe {{ *{name}.index_unchecked({index}) }}"),
                    Prec::Atom,
                    Scalar::U32,
                    BTreeSet::from([var]),
                );
                self.define((rid, 0), Self::cast(&read, ty));
            }
            None => return Err("load through unknown pointer".into()),
        }
        Ok(())
    }

    fn emit_store(&mut self, inst: &Instruction) -> Result<()> {
        let ptr = id(&inst.operands[0])?;
        let value = self.take_all(id(&inst.operands[1])?)?;
        match self.places.get(&ptr).cloned() {
            Some(Place::Var(v)) if self.vars[&v].kind == VarKind::Register => {
                self.used_regs.insert(v);
                self.hazard(v);
                let name = self.var_name(v);
                let writes: Vec<usize> = (0..4)
                    .filter(|&c| value[c].identity != Some((v, c as u32)))
                    .collect();
                let self_ref = writes.iter().any(|&c| value[c].deps.contains(&v));
                if writes.len() == 4 || (self_ref && writes.len() > 1) {
                    self.line(&format!(
                        "{name} = {};",
                        Self::vector_text(&value, Scalar::F32)
                    ));
                } else {
                    for c in writes {
                        self.line(&format!("{name}.{} = {};", SWIZZLE[c], value[c].text));
                    }
                }
            }
            Some(Place::Workgroup { var, index }) => {
                self.hazard(var);
                let name = self.var_name(var);
                let v = Self::cast(&value[0], Scalar::U32);
                self.line(&format!(
                    "unsafe {{ *{name}.index_unchecked_mut({index}) = {} }};",
                    v.text
                ));
            }
            other => return Err(format!("unsupported store target {other:?}")),
        }
        Ok(())
    }

    fn emit_inst(&mut self, inst: &Instruction) -> Result<()> {
        let ops = &inst.operands;
        match inst.class.opcode {
            Op::Load => self.emit_load(inst)?,
            Op::Store => self.emit_store(inst)?,
            Op::AccessChain => {
                let rid = result(inst)?;
                if let Some(Place::Workgroup { var, .. }) = self.places.get(&rid).cloned() {
                    let mut idx = self.take_all(id(&ops[1])?)?.remove(0);
                    if !idx.deps.is_empty() {
                        // the index must not see later register writes
                        let name = format!("v{rid}");
                        self.line(&format!("let {name}: {} = {};", idx.ty.rust(), idx.text));
                        idx = Root {
                            text: name,
                            prec: Prec::Atom,
                            deps: BTreeSet::new(),
                            literal: None,
                            ..idx
                        };
                    }
                    let index = format!("{} as usize", Self::operand(&idx, Prec::Cast));
                    self.places.insert(rid, Place::Workgroup { var, index });
                }
            }
            Op::SampledImage
            | Op::CompositeExtract
            | Op::CompositeInsert
            | Op::CompositeConstruct
            | Op::VectorShuffle => {}
            Op::ImageSampleExplicitLod => {
                let rid = result(inst)?;
                let Some(Handle::SampledImage { image, sampler }) =
                    self.handles.get(&id(&ops[0])?).cloned()
                else {
                    return Err("sample without sampled image".into());
                };
                let coord = self.take_all(id(&ops[1])?)?;
                let lod = self.take_all(id(&ops[3])?)?.remove(0);
                let coord = Self::vector_text(&coord, Scalar::F32);
                let (t, s) = (self.var_name(image), self.var_name(sampler));
                let flags = ops[2].unwrap_image_operands();
                let call = if flags == ImageOperands::LOD {
                    format!("sample_lod({t}, {s}, {coord}, {})", lod.text)
                } else if flags == ImageOperands::LOD | ImageOperands::CONST_OFFSET {
                    let mut offset = Vec::new();
                    for (c, _) in self.keys(id(&ops[4])?)? {
                        let v = self.const_u32(c)? as i32;
                        offset.push(if v < 0 {
                            format!("{{ {v} }}")
                        } else {
                            v.to_string()
                        });
                    }
                    format!(
                        "sample_lod_offset::<{}>({t}, {s}, {coord}, {})",
                        offset.join(", "),
                        lod.text
                    )
                } else {
                    return Err(format!("unsupported image operands {flags:?}"));
                };
                self.vector_result(rid, "Vec4", &call);
            }
            Op::ImageQuerySizeLod => {
                let rid = result(inst)?;
                let Some(Handle::Image(image)) = self.handles.get(&id(&ops[0])?).cloned() else {
                    return Err("size query without image".into());
                };
                if self.shapes[&rid] != (Scalar::U32, 2) {
                    return Err("size query result is not uvec2".into());
                }
                let lod = Self::cast(&self.take_all(id(&ops[1])?)?.remove(0), Scalar::U32);
                let call = format!("{}.query_size_lod({})", self.var_name(image), lod.text);
                self.vector_result(rid, "UVec2", &call);
            }
            Op::ImageQueryLevels => {
                let rid = result(inst)?;
                let Some(Handle::Image(image)) = self.handles.get(&id(&ops[0])?).cloned() else {
                    return Err("levels query without image".into());
                };
                let (ty, _) = self.shapes[&rid];
                let levels = Self::computed(
                    format!("{}.query_levels()", self.var_name(image)),
                    Prec::Atom,
                    Scalar::U32,
                    BTreeSet::new(),
                );
                self.define((rid, 0), Self::cast(&levels, ty));
            }
            Op::ImageWrite => {
                let Some(Handle::Image(image)) = self.handles.get(&id(&ops[0])?).cloned() else {
                    return Err("write without image".into());
                };
                let coord = self.take_all(id(&ops[1])?)?;
                let texel = self.take_all(id(&ops[2])?)?;
                if texel.len() != 4 || texel[0].ty != Scalar::F32 || coord.len() != 2 {
                    return Err("unsupported image write shape".into());
                }
                let coord = Self::vector_text(&coord, coord[0].ty);
                let texel = Self::vector_text(&texel, Scalar::F32);
                self.line(&format!(
                    "unsafe {{ {}.write({coord}, {texel}) }};",
                    self.var_name(image)
                ));
            }
            Op::ControlBarrier => {
                let scopes: Vec<u32> = ops
                    .iter()
                    .map(|o| self.const_u32(id(o)?))
                    .collect::<Result<_>>()?;
                if scopes != [2, 2, 24840] {
                    return Err(format!("unsupported barrier {scopes:?}"));
                }
                let mut shared: Vec<Id> = self
                    .vars
                    .iter()
                    .filter(|(_, v)| matches!(v.kind, VarKind::Workgroup { .. }))
                    .map(|(k, _)| *k)
                    .collect();
                shared.sort();
                for v in shared {
                    self.hazard(v);
                }
                self.line("barrier();");
            }
            op if is_component_op(op) => {
                let rid = result(inst)?;
                let (ty, width) = self.shapes[&rid];
                let keys = self.consumed(inst)?;
                let mut operands = Vec::with_capacity(keys.len());
                for k in keys {
                    operands.push(self.take(k)?);
                }
                let arity = operands.len() / width as usize;
                for c in 0..width as usize {
                    let comp: Vec<Root> = (0..arity)
                        .map(|i| operands[i * width as usize + c].clone())
                        .collect();
                    let root = self.component(inst, ty, &comp)?;
                    self.define((rid, c as u32), root);
                }
            }
            other => return Err(format!("unsupported instruction {other:?}")),
        }
        Ok(())
    }

    /// Bind an image call's vector result and expose its components.
    fn vector_result(&mut self, rid: Id, ty_name: &str, call: &str) {
        let (ty, width) = self.shapes[&rid];
        if (0..width).all(|c| self.uses.get(&(rid, c)).is_none_or(|u| u.count == 0)) {
            return;
        }
        let name = format!("v{rid}");
        self.line(&format!("let {name}: {ty_name} = {call};"));
        for c in 0..width {
            let mut root = Self::computed(
                format!("{name}.{}", SWIZZLE[c as usize]),
                Prec::Atom,
                ty,
                BTreeSet::new(),
            );
            root.atom = true;
            self.define((rid, c), root);
        }
    }

    fn block(&self, label: Id) -> Result<&'m dr::Block> {
        self.body
            .blocks
            .iter()
            .find(|b| b.label_id() == Some(label))
            .ok_or_else(|| format!("block %{label} missing"))
    }

    fn emit_region(&mut self, mut label: Id, stop: Option<Id>) -> Result<()> {
        loop {
            let block = self.block(label)?;
            let (term, rest) = block.instructions.split_last().ok_or("empty block")?;
            let mut merge = None;
            for inst in rest {
                if inst.class.opcode == Op::SelectionMerge {
                    merge = Some(id(&inst.operands[0])?);
                } else {
                    self.emit_inst(inst)?;
                }
            }
            match term.class.opcode {
                Op::Return if stop.is_none() => return Ok(()),
                Op::Branch => {
                    let target = id(&term.operands[0])?;
                    if Some(target) == stop {
                        return Ok(());
                    }
                    label = target;
                }
                Op::BranchConditional => {
                    let merge = merge.ok_or("conditional branch without selection merge")?;
                    let cond = self.take_all(id(&term.operands[0])?)?.remove(0);
                    let (t, f) = (id(&term.operands[1])?, id(&term.operands[2])?);
                    if f == merge {
                        self.line(&format!("if {} {{", cond.text));
                        self.region_body(t, merge)?;
                    } else if t == merge {
                        self.line(&format!("if !{} {{", Self::operand(&cond, Prec::Unary)));
                        self.region_body(f, merge)?;
                    } else {
                        self.line(&format!("if {} {{", cond.text));
                        self.region_body(t, merge)?;
                        self.line("} else {");
                        self.region_body(f, merge)?;
                    }
                    self.line("}");
                    label = merge;
                }
                other => return Err(format!("unsupported terminator {other:?}")),
            }
        }
    }

    fn region_body(&mut self, start: Id, merge: Id) -> Result<()> {
        self.indent += 1;
        self.emit_region(start, Some(merge))?;
        self.indent -= 1;
        Ok(())
    }

    /// whole-word occurrence of `name` in the emitted body
    fn mentions(&self, name: &str) -> bool {
        let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
        self.out.match_indices(name).any(|(i, _)| {
            !word(self.out[..i].chars().next_back())
                && !word(self.out[i + name.len()..].chars().next())
        })
    }

    fn run(mut self, source_path: &str) -> Result<String> {
        self.analyze()?;
        let start = self.body.blocks[0].label_id().ok_or("no entry block")?;
        self.emit_region(start, None)?;
        if !self.pending.is_empty() {
            return Err(format!("{} values never consumed", self.pending.len()));
        }

        // signature: resources in binding order, then built-ins, then shared
        let mut resources: Vec<(u32, String)> = Vec::new();
        let mut builtins = Vec::new();
        let mut shared = Vec::new();
        for var in self.vars.values() {
            let name = if self.mentions(&var.name) {
                var.name.clone()
            } else {
                format!("_{}", var.name)
            };
            let set = |binding: u32| format!("descriptor_set = 0, binding = {binding}");
            match var.kind {
                VarKind::Uniform { binding, len } => resources.push((
                    binding,
                    format!("#[spirv(uniform, {})] {name}: &[Vec4; {len}]", set(binding)),
                )),
                VarKind::Sampler { binding } => {
                    resources.push((
                        binding,
                        format!("#[spirv({})] {name}: &Sampler", set(binding)),
                    ));
                }
                VarKind::Texture { binding } => {
                    resources.push((binding, format!("#[spirv({})] {name}: &Tex", set(binding))));
                }
                VarKind::Storage { binding } => {
                    resources.push((binding, format!("#[spirv({})] {name}: &Uav", set(binding))));
                }
                VarKind::Input(b) => {
                    let attr = match b {
                        BuiltIn::GlobalInvocationId => "global_invocation_id",
                        BuiltIn::LocalInvocationId => "local_invocation_id",
                        BuiltIn::WorkgroupId => "workgroup_id",
                        other => return Err(format!("unsupported built-in {other:?}")),
                    };
                    builtins.push(format!("#[spirv({attr})] {name}: UVec3"));
                }
                VarKind::Workgroup { len } => {
                    shared.push(format!("#[spirv(workgroup)] {name}: &mut [u32; {len}]"))
                }
                VarKind::Register => {}
            }
        }
        resources.sort();
        builtins.sort();
        let params: Vec<String> = resources
            .into_iter()
            .map(|(_, p)| p)
            .chain(builtins)
            .chain(shared)
            .collect();

        let [x, y, z] = self.local_size;
        let mut src = String::new();
        writeln!(
            src,
            "//! Transpiled by `cargo xtask transpile` from `{source_path}`: the same"
        )
        .unwrap();
        writeln!(
            src,
            "//! per-component operations, minus its `NoContraction` decorations."
        )
        .unwrap();
        writeln!(src, "//! `r#` are the source's `vec4` registers.").unwrap();
        writeln!(src).unwrap();
        writeln!(
            src,
            "#![allow(unused_imports, unused_mut, unused_assignments, non_snake_case)]"
        )
        .unwrap();
        writeln!(src).unwrap();
        writeln!(src, "use spirv_std::arch::IndexUnchecked;").unwrap();
        writeln!(
            src,
            "use spirv_std::glam::{{IVec2, UVec2, UVec3, Vec2, Vec4}};"
        )
        .unwrap();
        writeln!(src, "use spirv_std::{{Sampler, spirv}};").unwrap();
        writeln!(src).unwrap();
        writeln!(src, "use crate::ops::*;").unwrap();
        writeln!(src).unwrap();
        writeln!(
            src,
            "#[spirv(compute(threads({x}, {y}, {z}), entry_point_name = \"{}\"))]",
            self.name
        )
        .unwrap();
        writeln!(src, "pub fn {}({}) {{", self.name, params.join(", ")).unwrap();
        for r in &self.used_regs {
            writeln!(src, "    let mut {} = Vec4::ZERO;", self.vars[r].name).unwrap();
        }
        src.push_str(&self.out);
        src.push_str("}\n");
        Ok(src)
    }
}
