//! A skeleton as the solver sees it: bones in parent-before-child order, the bind pose's local
//! rotations (joint limits read rotations off it), the joints the solver may move, and collision
//! spheres for self-contact.
//!
//! Joint kinds (axes in the bone's own local frame, which at bind lines up with the bind pose):
//!   Hinge       1 dof about `a`; limit `lim1` = angle about a, measured off bind
//!   HingeTwist  2 dof: hinge about `a` then twist about the bone line `b` (an elbow on a forearm
//!               that also pronates); `lim1` = hinge angle, `lim2` = twist angle
//!   Ball        3 dof; twist about `b` limited by `lim1`, swing inside an ellipse of radii `swing`
//!               about `a` and `b x a`, centred at `lim2` (a shoulder's cone isn't centred on bind)
//!   Free        3 rotations + 3 translations (in the parent frame): a root, e.g. the hips
//! Every joint is pulled back toward the animated pose with weight `stiffness` (the posture task).

use crate::math::{Quat, V3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Hinge, HingeTwist, Ball, Free }

#[derive(Clone, Debug)]
pub struct Joint {
    pub bone: usize,
    pub kind: Kind,
    pub a: V3,
    pub b: V3,
    pub lim1: [f64; 2],
    pub lim2: [f64; 2],
    pub swing: [f64; 2],
    pub limited: bool,
    /// Limits measured off the animated pose instead of the bind (a joint that may lend only so
    /// much to the IK: a spine, a shoulder blade), i.e. on the IK offset itself.
    pub limit_anim: bool,
    pub stiffness: f64,
    /// Rotational dof axes (bone frame); `nrot` of them are used.
    pub axes: [V3; 3],
    pub nrot: usize,
    pub ntrans: usize,
    /// First column of this joint's dofs in the QP (rotations, then translations).
    pub col: usize,
}

impl Joint {
    pub fn ndof(&self) -> usize { self.nrot + self.ntrans }
}

#[derive(Clone, Copy, Debug)]
pub struct Sphere { pub bone: usize, pub c: V3, pub r: f64, pub mask: u32 }

#[derive(Clone, Debug)]
pub struct Skeleton {
    pub parent: Vec<i32>,
    pub bind: Vec<Quat>,
    pub joints: Vec<Joint>,
    /// Joint index of each bone, or -1.
    pub bone_joint: Vec<i32>,
    /// Per bone: the joints on the path root -> bone (self included), ascending (so columns ascend).
    pub chain: Vec<Vec<u16>>,
    pub spheres: Vec<Sphere>,
    pub pairs: Vec<(u16, u16)>,
    /// Total dofs.
    pub n: usize,
    finalized: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum SkelError { Order, BadBone, Duplicate, Finalized, TooMany }

impl Skeleton {
    /// `parent[i] < i` for every non-root bone (three.js `traverse` order satisfies it).
    pub fn new(parent: Vec<i32>, bind: Vec<Quat>) -> Result<Skeleton, SkelError> {
        if parent.len() != bind.len() { return Err(SkelError::BadBone); }
        for (i, &p) in parent.iter().enumerate() { if p >= i as i32 { return Err(SkelError::Order); } }
        let nb = parent.len();
        Ok(Skeleton { parent, bind, joints: Vec::new(), bone_joint: vec![-1; nb], chain: Vec::new(), spheres: Vec::new(),
                      pairs: Vec::new(), n: 0, finalized: false })
    }

    pub fn nbones(&self) -> usize { self.parent.len() }

    #[allow(clippy::too_many_arguments)]
    pub fn add_joint(&mut self, bone: usize, kind: Kind, a: V3, b: V3, lim1: [f64; 2], lim2: [f64; 2], swing: [f64; 2],
                     limited: bool, stiffness: f64) -> Result<usize, SkelError> {
        if self.finalized { return Err(SkelError::Finalized); }
        if bone >= self.nbones() { return Err(SkelError::BadBone); }
        if self.bone_joint[bone] >= 0 { return Err(SkelError::Duplicate); }
        let a = a.norm_or(V3::X);
        let b = b.norm_or(V3::Y);
        let (axes, nrot, ntrans) = match kind {
            Kind::Hinge => ([a, V3::ZERO, V3::ZERO], 1, 0),
            Kind::HingeTwist => ([a, b, V3::ZERO], 2, 0),
            Kind::Ball => ([V3::X, V3::Y, V3::Z], 3, 0),
            Kind::Free => ([V3::X, V3::Y, V3::Z], 3, 3),
        };
        self.bone_joint[bone] = self.joints.len() as i32;
        self.joints.push(Joint { bone, kind, a, b, lim1, lim2, swing, limited, limit_anim: false, stiffness, axes, nrot, ntrans, col: 0 });
        Ok(self.joints.len() - 1)
    }

    pub fn add_sphere(&mut self, bone: usize, c: V3, r: f64, mask: u32) -> Result<usize, SkelError> {
        if bone >= self.nbones() { return Err(SkelError::BadBone); }
        self.spheres.push(Sphere { bone, c, r, mask });
        Ok(self.spheres.len() - 1)
    }

    pub fn add_pair(&mut self, i: usize, j: usize) -> Result<(), SkelError> {
        if i >= self.spheres.len() || j >= self.spheres.len() || i == j { return Err(SkelError::BadBone); }
        self.pairs.push((i as u16, j as u16));
        Ok(())
    }

    /// Order joints by bone, assign columns, build the chains.
    pub fn finalize(&mut self) -> Result<(), SkelError> {
        if self.finalized { return Ok(()); }
        self.joints.sort_by_key(|j| j.bone);
        let mut col = 0;
        for (ji, j) in self.joints.iter_mut().enumerate() {
            j.col = col;
            col += j.ndof();
            self.bone_joint[j.bone] = ji as i32;
        }
        if col > u16::MAX as usize || self.joints.len() > u16::MAX as usize { return Err(SkelError::TooMany); }
        self.n = col;
        let nb = self.nbones();
        self.chain = Vec::with_capacity(nb);
        for i in 0..nb {
            let mut c = match self.parent[i] { p if p >= 0 => self.chain[p as usize].clone(), _ => Vec::new() };
            if self.bone_joint[i] >= 0 { c.push(self.bone_joint[i] as u16); }
            self.chain.push(c);
        }
        self.finalized = true;
        Ok(())
    }

    pub fn is_finalized(&self) -> bool { self.finalized }
}
