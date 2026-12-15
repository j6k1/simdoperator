//! Common Backend Operator Implementation

use std::marker::PhantomData;
use std::ops::{Add, Mul, Sub};
use crate::backend::common::Backend;
use crate::traits::{Assume, BitsBitAnd, BitsBitNot, BitsBitOr, BitsBitXor, BitsShl, BitsShr, NativeBackend, SimdAdd, SimdBinaryOperator, SimdBitAnd, SimdBitNot, SimdBitOr, SimdBitXor, SimdConvert, SimdDemote, SimdMul, SimdPartialOperator, SimdPromote, SimdReg, SimdShiftWidth, SimdShl, SimdShr, SimdSplat, SimdSub, SimdUnaryOperator};
pub mod query;

pub struct SimdAddOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdAdd<SL,SR,SO> {
    sl:PhantomData<SL>,
    sr:PhantomData<SR>,
    so:PhantomData<SO>,
    backend: BE
}
impl<SL,SR,SO,BE> SimdAddOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdAdd<SL,SR,SO> {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            sl:PhantomData,
            sr:PhantomData,
            so:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,SL,SR,SO> SimdBinaryOperator<BE,SL,SR> for SimdAddOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdAdd<SL,SR,SO>,
      SO: From<SL> + From<SR> + Add<SO,Output=SO> + Copy {
    type Lhs = <BE as SimdAdd<SL,SR,SO>>::Lhs;
    type Rhs = <BE as SimdAdd<SL,SR,SO>>::Rhs;
    type Output = <BE as SimdAdd<SL,SR,SO>>::Output;
    type ScalarOutput = SO;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        unsafe { self.backend.add(l,r) }
    }

    #[inline(always)]
    fn apply_scalar(&self, l: SL, r: SR) -> SO {
        SO::from(l) + SO::from(r)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdBinaryOperator<BE,SL,SR> {
        f(self)
    }
}
impl<BE,SL,SR,SO> SimdPartialOperator<BE> for SimdAddOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdAdd<SL,SR,SO>,
      SO: From<SL> + From<SR> + Add<SO,Output=SO> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs subtraction in the SIMD registers
pub struct SimdSubOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdSub<SL,SR,SO> {
    sl:PhantomData<SL>,
    sr:PhantomData<SR>,
    so:PhantomData<SO>,
    backend: BE
}
impl<SL,SR,SO,BE> SimdSubOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdSub<SL,SR,SO> {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            sl:PhantomData,
            sr:PhantomData,
            so:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,SL,SR,SO> SimdBinaryOperator<BE,SL,SR> for SimdSubOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdSub<SL,SR,SO>,
      SO: From<SL> + From<SR> + Sub<SO,Output=SO> + Copy {
    type Lhs = <BE as SimdSub<SL,SR,SO>>::Lhs;
    type Rhs = <BE as SimdSub<SL,SR,SO>>::Rhs;
    type Output = <BE as SimdSub<SL,SR,SO>>::Output;
    type ScalarOutput = SO;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        unsafe { self.backend.sub(l,r) }
    }

    #[inline(always)]
    fn apply_scalar(&self, l: SL, r: SR) -> SO {
        SO::from(l) - SO::from(r)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdBinaryOperator<BE,SL,SR> {
        f(self)
    }
}
impl<BE,SL,SR,SO> SimdPartialOperator<BE> for SimdSubOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdSub<SL,SR,SO>,
      SO: From<SL> + From<SR> + Sub<SO,Output=SO> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs multiplication in the SIMD registers
pub struct SimdMulOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdMul<SL,SR,SO> {
    sl:PhantomData<SL>,
    sr:PhantomData<SR>,
    so:PhantomData<SO>,
    backend: BE
}
impl<SL,SR,SO,BE> SimdMulOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdMul<SL,SR,SO> {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            sl:PhantomData,
            sr:PhantomData,
            so:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,SL,SR,SO> SimdBinaryOperator<BE,SL,SR> for SimdMulOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdMul<SL,SR,SO>,
          <BE as SimdMul<SL,SR,SO>>::Output: Copy,
      SO: From<SL> + From<SR> + Mul<SO,Output=SO> + Copy {
    type Lhs = <BE as SimdMul<SL,SR,SO>>::Lhs;
    type Rhs = <BE as SimdMul<SL,SR,SO>>::Rhs;
    type Output = <BE as SimdMul<SL,SR,SO>>::Output;
    type ScalarOutput = SO;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        unsafe { self.backend.mul(l,r) }
    }

    #[inline(always)]
    fn apply_scalar(&self, l: SL, r: SR) -> SO {
        SO::from(l) * SO::from(r)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdBinaryOperator<BE,SL,SR> {
        f(self)
    }
}
impl<BE,SL,SR,SO> SimdPartialOperator<BE> for SimdMulOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdMul<SL,SR,SO>,
      SO: From<SL> + From<SR> + Mul<SO,Output=SO> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs scalar addition on SIMD registers
pub struct SimdScalarMulOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdMul<SL,SR,SO,Rhs=<BE as SimdReg<SR>>::Reg> +
              SimdSplat<SR>,
          SR: Copy {
    sl:PhantomData<SL>,
    so:PhantomData<SO>,
    value: <BE as SimdMul<SL,SR,SO>>::Rhs,
    sv:SR,
    backend: BE
}
impl<SL,SR,SO,BE> SimdScalarMulOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdMul<SL,SR,SO,Rhs=<BE as SimdReg<SR>>::Reg> +
              SimdSplat<SR>,
          SR: Copy {
    #[inline(always)]
    pub fn new(backend:&BE,r:SR) -> Self {
        Self {
            sl:PhantomData,
            so:PhantomData,
            value:unsafe { backend.splat(r) },
            sv:r,
            backend:backend.clone()
        }
    }
}
impl<BE,SL,SR,SO> SimdUnaryOperator<BE,SL> for SimdScalarMulOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdMul<SL,SR,SO,Rhs=<BE as SimdReg<SR>>::Reg> +
              SimdSplat<SR>,
          SR: Copy,
          <BE as SimdMul<SL,SR,SO>>::Output: Copy,
          SO: From<SL> + From<SR> + Mul<SO,Output=SO> + Copy {
    type Input = <BE as SimdMul<SL,SR,SO>>::Lhs;
    type Output = <BE as SimdMul<SL,SR,SO>>::Output;
    type ScalarOutput = SO;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Input) -> Self::Output {
        unsafe { self.backend.mul(l,self.value) }
    }

    #[inline(always)]
    fn apply_scalar(&self, i: SL) -> SO {
        SO::from(i) * SO::from(self.sv)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdUnaryOperator<BE,SL> {
        f(self)
    }
}
impl<BE,SL,SR,SO> SimdPartialOperator<BE> for SimdScalarMulOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdMul<SL,SR,SO,Rhs=<BE as SimdReg<SR>>::Reg> +
              SimdSplat<SR>,
          SR: Copy,
          SO: From<SL> + From<SR> + Mul<SO,Output=SO> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs bitwise OR on SIMD registers
pub struct SimdScalarBitOrOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitOr>::Bits> +
              SimdBitOr<S>,
          S: BitsBitOr {
    s:PhantomData<S>,
    value: <BE as SimdReg<<S as BitsBitOr>::Bits>>::Reg,
    sv:<S as BitsBitOr>::Bits,
    backend: BE
}
impl<S,BE> SimdScalarBitOrOperator<S,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<S> +
              SimdReg<<S as BitsBitOr>::Bits> +
              SimdBitOr<S> +
              SimdSplat<<S as BitsBitOr>::Bits>,
          S: BitsBitOr,
          <S as BitsBitOr>::Bits: Copy {
    #[inline(always)]
    pub fn new(backend:&BE,r:<S as BitsBitOr>::Bits) -> Self {
        Self {
            s:PhantomData,
            value:unsafe { <BE as SimdSplat<<S as BitsBitOr>::Bits>>::splat(backend,r) },
            sv:r,
            backend:backend.clone()
        }
    }
}
impl<BE,S> SimdUnaryOperator<BE,S> for SimdScalarBitOrOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitOr>::Bits> +
              SimdBitOr<S>,
          S: BitsBitOr + Copy,
          <S as BitsBitOr>::Bits: Copy {
    type Input = <BE as SimdReg<S>>::Reg;
    type Output = <BE as SimdReg<S>>::Reg;
    type ScalarOutput = S;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        unsafe { self.backend.bitor(i,self.value) }
    }

    #[inline(always)]
    fn apply_scalar(&self, i: S) -> S {
        i.bits_bitor(self.sv)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdUnaryOperator<BE,S> {
        f(self)
    }
}
impl<BE,S> SimdPartialOperator<BE> for SimdScalarBitOrOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitOr>::Bits> +
              SimdBitOr<S>,
          S: BitsBitOr {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs bitwise AND on SIMD registers
pub struct SimdScalarBitAndOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitAnd>::Bits> +
              SimdBitAnd<S>,
          S: BitsBitAnd {
    s:PhantomData<S>,
    value: <BE as SimdReg<<S as BitsBitAnd>::Bits>>::Reg,
    sv:<S as BitsBitAnd>::Bits,
    backend: BE
}
impl<S,BE> SimdScalarBitAndOperator<S,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<S> +
              SimdReg<<S as BitsBitAnd>::Bits> +
              SimdBitAnd<S> +
              SimdSplat<<S as BitsBitAnd>::Bits>,
          S: BitsBitAnd,
          <S as BitsBitAnd>::Bits: Copy {
    #[inline(always)]
    pub fn new(backend:&BE,r:<S as BitsBitAnd>::Bits) -> Self {
        Self {
            s:PhantomData,
            value:unsafe { <BE as SimdSplat<<S as BitsBitAnd>::Bits>>::splat(backend,r) },
            sv:r,
            backend:backend.clone()
        }
    }
}
impl<BE,S> SimdUnaryOperator<BE,S> for SimdScalarBitAndOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitAnd>::Bits> +
              SimdBitAnd<S>,
          S: BitsBitAnd + Copy,
          <S as BitsBitAnd>::Bits: Copy {
    type Input = <BE as SimdReg<S>>::Reg;
    type Output = <BE as SimdReg<S>>::Reg;
    type ScalarOutput = S;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        unsafe { self.backend.bitand(i,self.value) }
    }

    #[inline(always)]
    fn apply_scalar(&self, i: S) -> S {
        i.bits_bitand(self.sv)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdUnaryOperator<BE,S> {
        f(self)
    }
}
impl<BE,S> SimdPartialOperator<BE> for SimdScalarBitAndOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitAnd>::Bits> +
              SimdBitAnd<S>,
          S: BitsBitAnd {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs bitwise XOR on SIMD registers
pub struct SimdScalarBitXorOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitXor>::Bits> +
              SimdBitXor<S>,
          S: BitsBitXor {
    s:PhantomData<S>,
    value: <BE as SimdReg<<S as BitsBitXor>::Bits>>::Reg,
    sv:<S as BitsBitXor>::Bits,
    backend: BE
}
impl<S,BE> SimdScalarBitXorOperator<S,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<S> +
              SimdReg<<S as BitsBitXor>::Bits> +
              SimdBitXor<S> +
              SimdSplat<<S as BitsBitXor>::Bits>,
          S: BitsBitXor,
          <S as BitsBitXor>::Bits: Copy {
    #[inline(always)]
    pub fn new(backend:&BE,r:<S as BitsBitXor>::Bits) -> Self {
        Self {
            s:PhantomData,
            value:unsafe { <BE as SimdSplat<<S as BitsBitXor>::Bits>>::splat(backend,r) },
            sv:r,
            backend:backend.clone()
        }
    }
}
impl<BE,S> SimdUnaryOperator<BE,S> for SimdScalarBitXorOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitXor>::Bits> +
              SimdBitXor<S>,
          S: BitsBitXor + Copy,
          <S as BitsBitXor>::Bits: Copy {
    type Input = <BE as SimdReg<S>>::Reg;
    type Output = <BE as SimdReg<S>>::Reg;
    type ScalarOutput = S;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        unsafe { self.backend.bitxor(i,self.value) }
    }

    #[inline(always)]
    fn apply_scalar(&self, i: S) -> S {
        i.bits_bitxor(self.sv)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdUnaryOperator<BE,S> {
        f(self)
    }
}
impl<BE,S> SimdPartialOperator<BE> for SimdScalarBitXorOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitXor>::Bits> +
              SimdBitXor<S>,
          S: BitsBitXor {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs elementwise bitwise OR between two SIMD registers
pub struct SimdBitOrOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitOr>::Bits> +
              SimdBitOr<S>,
          S: BitsBitOr {
    s:PhantomData<S>,
    backend: BE
}
impl<S,BE> SimdBitOrOperator<S,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<S> +
              SimdReg<<S as BitsBitOr>::Bits> +
              SimdBitOr<S>,
          S: BitsBitOr {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            s:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,S> SimdBinaryOperator<BE,S,<S as BitsBitOr>::Bits> for SimdBitOrOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitOr>::Bits> +
              SimdBitOr<S>,
          S: BitsBitOr + Copy {
    type Lhs = <BE as SimdReg<S>>::Reg;
    type Rhs = <BE as SimdReg<<S as BitsBitOr>::Bits>>::Reg;
    type Output = <BE as SimdReg<S>>::Reg;
    type ScalarOutput = S;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        unsafe { self.backend.bitor(l,r) }
    }

    #[inline(always)]
    fn apply_scalar(&self, l: S, r: <S as BitsBitOr>::Bits) -> S {
        l.bits_bitor(r)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdBinaryOperator<BE,S,<S as BitsBitOr>::Bits> {
        f(self)
    }
}
impl<BE,S> SimdPartialOperator<BE> for SimdBitOrOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitOr>::Bits> +
              SimdBitOr<S>,
          S: BitsBitOr {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs elementwise bitwise AND between two SIMD registers
pub struct SimdBitAndOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitAnd>::Bits> +
              SimdBitAnd<S>,
          S: BitsBitAnd {
    s:PhantomData<S>,
    backend: BE
}
impl<S,BE> SimdBitAndOperator<S,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<S> +
              SimdReg<<S as BitsBitAnd>::Bits> +
              SimdBitAnd<S>,
          S: BitsBitAnd {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            s:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,S> SimdBinaryOperator<BE,S,<S as BitsBitAnd>::Bits> for SimdBitAndOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitAnd>::Bits> +
              SimdBitAnd<S>,
          S: BitsBitAnd + Copy {
    type Lhs = <BE as SimdReg<S>>::Reg;
    type Rhs = <BE as SimdReg<<S as BitsBitAnd>::Bits>>::Reg;
    type Output = <BE as SimdReg<S>>::Reg;
    type ScalarOutput = S;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        unsafe { self.backend.bitand(l,r) }
    }

    #[inline(always)]
    fn apply_scalar(&self, l: S, r: <S as BitsBitAnd>::Bits) -> S {
        l.bits_bitand(r)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdBinaryOperator<BE,S,<S as BitsBitAnd>::Bits> {
        f(self)
    }
}
impl<BE,S> SimdPartialOperator<BE> for SimdBitAndOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitAnd>::Bits> +
              SimdBitAnd<S>,
          S: BitsBitAnd {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs elementwise bitwise XOR between two SIMD registers
pub struct SimdBitXorOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitXor>::Bits> +
              SimdBitXor<S>,
          S: BitsBitXor {
    s:PhantomData<S>,
    backend: BE
}
impl<S,BE> SimdBitXorOperator<S,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<S> +
              SimdReg<<S as BitsBitXor>::Bits> +
              SimdBitXor<S>,
          S: BitsBitXor {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            s:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,S> SimdBinaryOperator<BE,S,<S as BitsBitXor>::Bits> for SimdBitXorOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitXor>::Bits> +
              SimdBitXor<S>,
          S: BitsBitXor + Copy {
    type Lhs = <BE as SimdReg<S>>::Reg;
    type Rhs = <BE as SimdReg<<S as BitsBitXor>::Bits>>::Reg;
    type Output = <BE as SimdReg<S>>::Reg;
    type ScalarOutput = S;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        unsafe { self.backend.bitxor(l,r) }
    }

    #[inline(always)]
    fn apply_scalar(&self, l: S, r: <S as BitsBitXor>::Bits) -> S {
        l.bits_bitxor(r)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdBinaryOperator<BE,S,<S as BitsBitXor>::Bits> {
        f(self)
    }
}
impl<BE,S> SimdPartialOperator<BE> for SimdBitXorOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdReg<<S as BitsBitXor>::Bits> +
              SimdBitXor<S>,
          S: BitsBitXor {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs bitwise NOT in the SIMD registers
pub struct SimdBitNotOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdBitNot<S>,
          S: BitsBitNot {
    s:PhantomData<S>,
    backend: BE
}
impl<S,BE> SimdBitNotOperator<S,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<S> +
              SimdBitNot<S>,
          S: BitsBitNot {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            s:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,S> SimdUnaryOperator<BE,S> for SimdBitNotOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdBitNot<S>,
          S: BitsBitNot + Copy {
    type Input = <BE as SimdReg<S>>::Reg;
    type Output = <BE as SimdReg<S>>::Reg;
    type ScalarOutput = S;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        unsafe { self.backend.bitnot(i) }
    }

    #[inline(always)]
    fn apply_scalar(&self, i: S) -> S {
        i.bits_bitnot()
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdUnaryOperator<BE,S> {
        f(self)
    }
}
impl<BE,S> SimdPartialOperator<BE> for SimdBitNotOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdBitNot<S>,
          S: BitsBitNot {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs scalar left bit shift on SIMD registers
pub struct SimdShlOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdShiftWidth<S> +
              SimdShl<S>,
          S: BitsShl {
    s:PhantomData<S>,
    value: <BE as SimdReg<S>>::ShiftWidth,
    sw:usize,
    backend: BE
}
impl<S,BE> SimdShlOperator<S,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<S> +
              SimdShiftWidth<S> +
              SimdShl<S>,
          S: BitsShl {
    #[inline(always)]
    pub fn new(backend:&BE,w:usize) -> Self {
        Self {
            s:PhantomData,
            value:unsafe { backend.shift_width(w) },
            sw:w,
            backend:backend.clone()
        }
    }
}
impl<BE,S> SimdUnaryOperator<BE,S> for SimdShlOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdShiftWidth<S> +
              SimdShl<S>,
          S: BitsShl + Copy {
    type Input = <BE as SimdReg<S>>::Reg;
    type Output = <BE as SimdReg<S>>::Reg;
    type ScalarOutput = S;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        unsafe { self.backend.shl(i,self.value) }
    }

    #[inline(always)]
    fn apply_scalar(&self, i: S) -> S {
        i.bits_shl(self.sw)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdUnaryOperator<BE,S> {
        f(self)
    }
}
impl<BE,S> SimdPartialOperator<BE> for SimdShlOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdShiftWidth<S> +
              SimdShl<S>,
          S: BitsShl {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs scalar right bit shift on SIMD registers
pub struct SimdShrOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdShiftWidth<S> +
              SimdShr<S>,
          S: BitsShr {
    s:PhantomData<S>,
    value: <BE as SimdReg<S>>::ShiftWidth,
    sw:usize,
    backend: BE
}
impl<S,BE> SimdShrOperator<S,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<S> +
              SimdShiftWidth<S> +
              SimdShr<S>,
          S: BitsShr {
    #[inline(always)]
    pub fn new(backend:&BE,w:usize) -> Self {
        Self {
            s:PhantomData,
            value:unsafe { backend.shift_width(w) },
            sw:w,
            backend:backend.clone()
        }
    }
}
impl<BE,S> SimdUnaryOperator<BE,S> for SimdShrOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdShiftWidth<S> +
              SimdShr<S>,
          S: BitsShr + Copy {
    type Input = <BE as SimdReg<S>>::Reg;
    type Output = <BE as SimdReg<S>>::Reg;
    type ScalarOutput = S;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        unsafe { self.backend.shr(i,self.value) }
    }

    #[inline(always)]
    fn apply_scalar(&self, i: S) -> S {
        i.bits_shr(self.sw)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdUnaryOperator<BE,S> {
        f(self)
    }
}
impl<BE,S> SimdPartialOperator<BE> for SimdShrOperator<S,BE>
    where BE: Backend + NativeBackend +
              SimdReg<S> +
              SimdShiftWidth<S> +
              SimdShr<S>,
          S: BitsShr {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs upcasting of the element type on SIMD registers
pub struct SimdPromoteOperator<SS,SD,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SS> +
              SimdReg<SD> +
              SimdPromote<SS,SD>,
          SD: From<SS> {
    ss:PhantomData<SS>,
    sd:PhantomData<SD>,
    backend: BE
}
impl<SS,SD,BE> SimdPromoteOperator<SS,SD,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<SS> +
              SimdReg<SD> +
              SimdPromote<SS,SD>,
          SD: From<SS> {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            ss:PhantomData,
            sd:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,SS,SD> SimdUnaryOperator<BE,SS> for SimdPromoteOperator<SS,SD,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SS> +
              SimdReg<SD> +
              SimdPromote<SS,SD>,
          SD: From<SS> + Copy,
          <BE as SimdPromote<SS,SD>>::Output: Copy {
    type Input = <BE as SimdReg<SS>>::Reg;
    type Output = <BE as SimdPromote<SS,SD>>::Output;
    type ScalarOutput = SD;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        unsafe { self.backend.promotion(i) }
    }

    #[inline(always)]
    fn apply_scalar(&self, i: SS) -> SD {
        SD::from(i)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdUnaryOperator<BE,SS> {
        f(self)
    }
}
impl<BE,SS,SD> SimdPartialOperator<BE> for SimdPromoteOperator<SS,SD,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SS> +
              SimdReg<SD> +
              SimdPromote<SS,SD>,
          SD: From<SS> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs downcasting of the element type on SIMD registers
pub struct SimdDemoteOperator<SS,SD,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SS> +
              SimdReg<SD> +
              SimdDemote<SS,SD>,
          SS: Assume<SD> {
    ss:PhantomData<SS>,
    sd:PhantomData<SD>,
    backend: BE
}
impl<SS,SD,BE> SimdDemoteOperator<SS,SD,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<SS> +
              SimdReg<SD> +
              SimdDemote<SS,SD>,
          SS: Assume<SD> {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            ss:PhantomData,
            sd:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,SS,SD> SimdUnaryOperator<BE,SS> for SimdDemoteOperator<SS,SD,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SS> +
              SimdReg<SD> +
              SimdDemote<SS,SD>,
          SS: Assume<SD>,
          SD: Copy,
          <BE as SimdDemote<SS,SD>>::Input: Copy {
    type Input = <BE as SimdDemote<SS,SD>>::Input;
    type Output = <BE as SimdReg<SD>>::Reg;
    type ScalarOutput = SD;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        unsafe { self.backend.demotion(i) }
    }

    #[inline(always)]
    fn apply_scalar(&self, i: SS) -> SD {
        i.assume()
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdUnaryOperator<BE,SS> {
        f(self)
    }
}
impl<BE,SS,SD> SimdPartialOperator<BE> for SimdDemoteOperator<SS,SD,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SS> +
              SimdReg<SD> +
              SimdDemote<SS,SD>,
          SS: Assume<SD> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs conversion of the element type on SIMD registers
pub struct SimdConvertOperator<SS,SD,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SS> +
              SimdReg<SD> +
              SimdConvert<SS,SD>,
          SS: Assume<SD> {
    ss:PhantomData<SS>,
    sd:PhantomData<SD>,
    backend: BE
}
impl<SS,SD,BE> SimdConvertOperator<SS,SD,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<SS> +
              SimdReg<SD> +
              SimdConvert<SS,SD>,
          SS: Assume<SD> {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            ss:PhantomData,
            sd:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,SS,SD> SimdUnaryOperator<BE,SS> for SimdConvertOperator<SS,SD,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SS> +
              SimdReg<SD> +
              SimdConvert<SS,SD>,
          SS: Assume<SD>,
          SD: Copy,
          <BE as SimdConvert<SS,SD>>::Output: Copy {
    type Input = <BE as SimdConvert<SS,SD>>::Input;
    type Output = <BE as SimdConvert<SS,SD>>::Output;
    type ScalarOutput = SD;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        unsafe { self.backend.convert(i) }
    }

    #[inline(always)]
    fn apply_scalar(&self, i: SS) -> SD {
        i.assume()
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdUnaryOperator<BE,SS> {
        f(self)
    }
}
impl<BE,SS,SD> SimdPartialOperator<BE> for SimdConvertOperator<SS,SD,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SS> +
              SimdReg<SD> +
              SimdConvert<SS,SD>,
          SS: Assume<SD> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
