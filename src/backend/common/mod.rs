//! Common Backend Implementation

pub mod operator;

use std::fmt::Debug;
use std::marker::PhantomData;
use std::ops::{Add, AddAssign, Mul};
use crate::traits::{SimdMask, SimdLoad, SimdStore, SimdReg, SimdLanes, SimdRows, SimdAdd, SimdSub, SimdStoreSeq, SimdSplat, SimdCols, BitsBitAnd, BitsBitOr, BitsBitXor, BitsBitNot, SimdBitXor, BitsShl, BitsShr, SimdShr, Assume, SupportedOperation, FoldRegs, SimdOuterProduct, SimdShiftWidth, SimdLoadSeq, SimdScalarMulVectorInto, SimdHSum, SimdZero, SimdPartialDot, SimdDotKernel, IsScalar, SimdMatMulKernel, SimdQueryVector, SimdBinaryOperator, NativeBackend, Dim, DimOne, Loader, Mapper, BinaryOperator, ToSimdBinaryOperator, SimdResolvePartialBinaryOperator, SimdResolveBinaryOperator, SimdPartialLoadSeq, SimdPartialStoreSeq, SimdPartialLoad, SimdRegBuf, SimdPartialStore, SimdLoadAligned, SimdStoreAligned, Sign, SimdSign, SimdLinearCombinationKernel, SimdQueryAssignVector, RegsCount, SimdUnaryOperator, UnaryOperator, ToSimdUnaryOperator, SimdResolvePartialUnaryOperator, SimdResolveUnaryOperator, SimdScalarQueryVector, SimdScalarQueryAssignVector, SimdScalarQueryVectorInto, SimdScalarQueryMatrix, SimdScalarQueryAssignMatrix, SimdUnaryQueryVector, SimdBitOpQueryVector, SimdQueryAssignMatrix, SimdUnaryQueryMatrix};
use crate::{ColumnMajorMatrix, MatrixMutView, MatrixView, OwnedVector, VectorMutView, VectorView};
use crate::error::InstantiationError;
use crate::traits::kernel::{SimdCombinationQueryVectorKernel, SimdUnaryCombinationQueryVectorKernel};

/// A trait that defines the instantiation of a SIMD arithmetic backend
pub trait Backend: Sized + Send + Sync + 'static {
    fn new() -> Result<Self,InstantiationError>;
}
/// Calculate the number of registers actually used
pub const fn used_regs<BE,T,const REGS: usize, const N: usize>() -> usize where BE: SimdLanes<T> {
    (N % (REGS * <BE as SimdLanes<T>>::LANES)) / <BE as SimdLanes<T>>::LANES
}
/// Calculate a size that does not fit within the SIMD register size
pub const fn remaining<BE,T,const N: usize>() -> usize where BE: SimdLanes<T> {
    N % <BE as SimdLanes<T>>::LANES
}
/// A set of one or more registers
#[derive(Clone,Copy)]
pub struct Regs<R,const N:usize> where R: Copy {
    regs:[R;N]
}
impl<R,const N:usize> Regs<R,N> where R: Copy {
    #[inline(always)]
    pub fn new(regs:[R;N]) -> Self {
        Regs { regs }
    }
}
impl<R,const N:usize> AsRef<[R;N]> for Regs<R,N>
    where R: Copy {
    #[inline(always)]
    fn as_ref(&self) -> &[R;N] {
        &self.regs
    }
}
impl<R,const N:usize> RegsCount for Regs<R,N>
    where R: Copy {
    const REGS_COUNT: usize = N;
}
impl<S,BE: SimdReg<S> + SimdAdd<S,S,S>> FoldRegs<S,BE> for Regs<<BE as SimdReg<S>>::Reg,1>
    where <BE as SimdReg<S>>::Reg: Copy {
    #[inline(always)]
    fn fold(&self,_: &BE) -> <BE as SimdReg<S>>::Reg {
        self.regs[0]
    }
}
impl<S,BE> FoldRegs<S,BE> for Regs<<BE as SimdReg<S>>::Reg,2>
    where BE: SimdReg<S> +
              SimdAdd<S,S,S,Lhs=<BE as SimdReg<S>>::Reg,Rhs=<BE as SimdReg<S>>::Reg,Output=<BE as SimdReg<S>>::Reg>,
          <BE as SimdReg<S>>::Reg: Copy {
    #[inline(always)]
    fn fold(&self,backend: &BE) -> <BE as SimdReg<S>>::Reg {
        unsafe {
            backend.add(self.regs[0],self.regs[1])
        }
    }
}
impl<S,BE> FoldRegs<S,BE> for Regs<<BE as SimdReg<S>>::Reg,4>
    where BE: SimdReg<S> +
          SimdAdd<S,S,S,Lhs=<BE as SimdReg<S>>::Reg,Rhs=<BE as SimdReg<S>>::Reg,Output=<BE as SimdReg<S>>::Reg>,
          <BE as SimdReg<S>>::Reg: Copy {
    #[inline(always)]
    fn fold(&self,backend: &BE) -> <BE as SimdReg<S>>::Reg {
        unsafe {
            backend.add(backend.add(self.regs[0],self.regs[1]),backend.add(self.regs[2],self.regs[3]))
        }
    }
}
impl IsScalar for i8 {}
impl IsScalar for u8 {}
impl IsScalar for i16 {}
impl IsScalar for u16 {}
impl IsScalar for i32 {}
impl IsScalar for u32 {}
impl IsScalar for i64 {}
impl IsScalar for u64 {}
impl IsScalar for i128 {}
impl IsScalar for u128 {}
impl IsScalar for f32 {}
impl IsScalar for f64 {}
#[inline(always)]
pub const fn mm_shuffle(z: i32, y: i32, x: i32, w: i32) -> i32 {
    (z << 6) | (y << 4) | (x << 2) | w
}
impl<T,BE> SimdPartialLoad<T> for BE
    where Self: SimdLoadAligned<T> + SimdReg<T> + SimdRegBuf {
    #[inline(always)]
    unsafe fn partial_load(&self, input: &[T], rem: usize) -> Self::Reg {
        let tmp = unsafe { <Self as SimdRegBuf>::initialized(input,rem) };

        unsafe { self.load_aligned(tmp.as_ref().as_ptr() as *const u8 as *const T) }
    }
}
impl<T,BE> SimdPartialStore<T> for BE
    where Self: SimdStoreAligned<T> + SimdReg<T> + SimdRegBuf,
          T: Copy {
    #[inline(always)]
    unsafe fn partial_store(&self, output: &mut [T], reg: Self::Reg, rem: usize) {
        let mut tmp = unsafe { <Self as SimdRegBuf>::uninit() };

        unsafe { self.store_aligned(tmp.as_mut().as_mut_ptr() as *mut u8 as *mut T, reg) };

        let src: &[T] = unsafe { std::slice::from_raw_parts(tmp.as_ref().as_ptr() as *const u8 as *const T, rem) };

        output[..rem].copy_from_slice(src);
    }
}
impl<T,BE> SimdLoadSeq<T,Regs<<Self as SimdReg<T>>::Reg,1>> for BE
    where BE: Backend +
              SimdLanes<T> +
              SimdReg<T> +
              SimdLoad<T> {
    #[inline(always)]
    unsafe fn load_seq(&self, ptr: *const T) -> Regs<<Self as SimdReg<T>>::Reg,1> {
        let reg = unsafe { self.load(ptr) };
        Regs::new([reg])
    }
}
impl<T,BE> SimdLoadSeq<T,Regs<<Self as SimdReg<T>>::Reg,2>> for BE
    where BE: Backend +
              SimdLanes<T> +
              SimdReg<T> +
              SimdLoad<T> {
    #[inline(always)]
    unsafe fn load_seq(&self, ptr: *const T) -> Regs<<Self as SimdReg<T>>::Reg,2> {
        let a = unsafe { self.load(ptr) };
        let b = unsafe { self.load(ptr.add(<Self as SimdLanes<T>>::LANES)) };
        Regs::new([a,b])
    }
}
impl<T,BE> SimdLoadSeq<T,Regs<<Self as SimdReg<T>>::Reg,4>> for BE
    where BE: Backend +
              SimdLanes<T> +
              SimdReg<T> +
              SimdLoad<T> {
    #[inline(always)]
    unsafe fn load_seq(&self, ptr: *const T) -> Regs<<Self as SimdReg<T>>::Reg,4> {
        let a = unsafe { self.load(ptr) };
        let b = unsafe { self.load(ptr.add(<Self as SimdLanes<T>>::LANES)) };
        let c = unsafe { self.load(ptr.add(<Self as SimdLanes<T>>::LANES * 2)) };
        let d = unsafe { self.load(ptr.add(<Self as SimdLanes<T>>::LANES * 3)) };
        Regs::new([a,b,c,d])
    }
}
impl<T,BE> SimdPartialLoadSeq<T,Regs<<Self as SimdReg<T>>::Reg,1>> for BE
    where BE: Backend +
              SimdLanes<T> +
              SimdReg<T> +
              SimdLoad<T> +
              SimdPartialLoad<T>,
          T: Default + Copy {
    #[inline(always)]
    unsafe fn partial_load_seq<const N: usize>(&self, input: &[T]) -> Regs<<Self as SimdReg<T>>::Reg,1> {
        let rem = remaining::<Self,T,N>();

        unsafe {
            Regs::new([self.partial_load(input, rem)])
        }
    }
}
impl<T,BE> SimdPartialLoadSeq<T,Regs<<Self as SimdReg<T>>::Reg,2>> for BE
    where BE: Backend +
              SimdLanes<T> +
              SimdReg<T> +
              SimdLoad<T> +
              SimdZero<T> +
              SimdPartialLoad<T>,
          T: Default + Copy {
    #[inline(always)]
    unsafe fn partial_load_seq<const N: usize>(&self, input: &[T]) -> Regs<<Self as SimdReg<T>>::Reg,2> {
        let rem = remaining::<Self,T,N>();
        let used_regs = used_regs::<Self,T,2,N>();

        let preg = if rem == 0 {
            unsafe { <BE as SimdZero<T>>::zero() }
        } else {
            let offset = used_regs * <Self as SimdLanes<T>>::LANES;

            unsafe {
                self.partial_load(&input[offset..],rem)
            }
        };

        match used_regs {
            0 => {
                Regs::new([preg, unsafe { <BE as SimdZero<T>>::zero() }])
            },
            1 => {
                unsafe {
                    Regs::new([self.load(input.as_ptr()), preg])
                }
            },
            _ => {
                Regs::new([unsafe { <BE as SimdZero<T>>::zero() }, unsafe { <BE as SimdZero<T>>::zero() }])
            }
        }
    }
}
impl<T,BE> SimdPartialLoadSeq<T,Regs<<Self as SimdReg<T>>::Reg,4>> for BE
    where BE: Backend +
              SimdLanes<T> +
              SimdReg<T> +
              SimdLoad<T> +
              SimdZero<T> +
              SimdPartialLoad<T>,
          T: Default + Copy {
    #[inline(always)]
    unsafe fn partial_load_seq<const N: usize>(&self, input: &[T]) -> Regs<<Self as SimdReg<T>>::Reg,4> {
        let rem = remaining::<Self,T,N>();
        let used_regs = used_regs::<Self,T,4,N>();

        let preg = if rem == 0 {
            unsafe { <BE as SimdZero<T>>::zero() }
        } else {
            let offset = used_regs * <Self as SimdLanes<T>>::LANES;

            unsafe {
                self.partial_load(&input[offset..],rem)
            }
        };

        match used_regs {
            0 => {
                Regs::new([
                    preg,
                    unsafe { <BE as SimdZero<T>>::zero() },
                    unsafe { <BE as SimdZero<T>>::zero() },
                    unsafe { <BE as SimdZero<T>>::zero() }])
            },
            1 => {
                unsafe {
                    Regs::new([
                        self.load(input.as_ptr()),
                        preg,
                        <BE as SimdZero<T>>::zero(),
                        <BE as SimdZero<T>>::zero()])
                }
            },
            2 => {
                unsafe {
                    Regs::new([
                        self.load(input.as_ptr()),
                        self.load(input[<Self as SimdLanes<T>>::LANES..].as_ptr()),
                        preg,
                        <BE as SimdZero<T>>::zero()])
                }
            },
            3 => {
                unsafe {
                    Regs::new([
                        self.load(input.as_ptr()),
                        self.load(input[<Self as SimdLanes<T>>::LANES..].as_ptr()),
                        self.load(input[(<Self as SimdLanes<T>>::LANES * 2)..].as_ptr()),
                        preg
                    ])
                }
            },
            _ => {
                Regs::new([
                    unsafe { <BE as SimdZero<T>>::zero() },
                    unsafe { <BE as SimdZero<T>>::zero() },
                    unsafe { <BE as SimdZero<T>>::zero() },
                    unsafe { <BE as SimdZero<T>>::zero() }
                ])
            }
        }
    }
}
impl<T,BE> SimdStoreSeq<T,Regs<<Self as SimdReg<T>>::Reg,1>> for BE
    where BE: Backend +
              SimdLanes<T> +
              SimdReg<T> +
              SimdStore<T> +
              SimdLanes<T> +
              SimdReg<T> +
              SimdStore<T> {
    #[inline(always)]
    unsafe fn store_seq(&self, ptr: *mut T, regs: Regs<<Self as SimdReg<T>>::Reg,1>) {
        let &[reg] = regs.as_ref();

        unsafe {
            self.store(ptr, reg);
        }
    }
}
impl<T,BE> SimdStoreSeq<T,Regs<<Self as SimdReg<T>>::Reg,2>> for BE
    where BE: Backend +
              SimdLanes<T> +
              SimdReg<T> +
              SimdStore<T> +
              SimdLanes<T> +
              SimdReg<T> +
              SimdStore<T> {
    #[inline(always)]
    unsafe fn store_seq(&self, ptr: *mut T, regs: Regs<<Self as SimdReg<T>>::Reg,2>) {
        let &[a,b] = regs.as_ref();

        unsafe {
            self.store(ptr, a);
            self.store(ptr.add(1 * <Self as SimdLanes<T>>::LANES),b);
        }
    }
}
impl<T,BE> SimdStoreSeq<T,Regs<<Self as SimdReg<T>>::Reg,4>> for BE
    where BE: Backend +
              SimdLanes<T> +
              SimdReg<T> +
              SimdStore<T> {
    #[inline(always)]
    unsafe fn store_seq(&self, ptr: *mut T, regs: Regs<<Self as SimdReg<T>>::Reg,4>) {
        let &[a,b,c,d] = regs.as_ref();

        unsafe {
            self.store(ptr, a);
            self.store(ptr.add(1 * <Self as SimdLanes<T>>::LANES),b);
            self.store(ptr.add(2 * <Self as SimdLanes<T>>::LANES), c);
            self.store(ptr.add(3 * <Self as SimdLanes<T>>::LANES),d);
        }
    }
}
impl<T,BE> SimdPartialStoreSeq<T,Regs<<Self as SimdReg<T>>::Reg,1>> for BE
    where BE: Backend +
              SimdLanes<T> +
              SimdReg<T> +
              SimdStore<T> +
              SimdLanes<T> +
              SimdReg<T> +
              SimdStore<T> +
              SimdPartialStore<T> +
              SimdRegBuf,
          T: Default + Copy  {
    #[inline(always)]
    unsafe fn partial_store_seq<const N: usize>(&self, output: &mut [T], regs: Regs<<Self as SimdReg<T>>::Reg,1>) {
        let rem = remaining::<Self,T,N>();

        let &[reg] = regs.as_ref();

        unsafe {
            self.partial_store(output,reg,rem)
        }
    }
}
impl<T,BE> SimdPartialStoreSeq<T,Regs<<Self as SimdReg<T>>::Reg,2>> for BE
    where BE: Backend +
              SimdLanes<T> +
              SimdReg<T> +
              SimdStore<T> +
              SimdLanes<T> +
              SimdReg<T> +
              SimdStore<T> +
              SimdZero<T> +
              SimdPartialStore<T> +
              SimdRegBuf,
          T: Default + Copy  {
    #[inline(always)]
    unsafe fn partial_store_seq<const N: usize>(&self, output: &mut [T], regs: Regs<<Self as SimdReg<T>>::Reg,2>) {
        let used_regs = used_regs::<Self,T,2,N>();
        let rem = remaining::<Self,T,N>();

        let &[a,b] = regs.as_ref();

        match used_regs {
            1 => unsafe { self.store(output.as_mut_ptr(),a) },
            _ => ()
        }

        if rem > 0 {
            let r = match used_regs {
                0 => a,
                1 => b,
                _ => unsafe { <BE as SimdZero<T>>::zero() },
            };

            let offset = used_regs * <Self as SimdLanes<T>>::LANES;

            unsafe {
                self.partial_store(&mut output[offset..],r,rem)
            }
        }
    }
}
impl<T,BE> SimdPartialStoreSeq<T,Regs<<Self as SimdReg<T>>::Reg,4>> for BE
    where BE: Backend +
              SimdLanes<T> +
              SimdReg<T> +
              SimdStore<T> +
              SimdLanes<T> +
              SimdReg<T> +
              SimdStore<T> +
              SimdZero<T> +
              SimdPartialStore<T> +
              SimdRegBuf,
          T: Default + Copy  {
    #[inline(always)]
    unsafe fn partial_store_seq<const N: usize>(&self, output: &mut [T], regs: Regs<<Self as SimdReg<T>>::Reg,4>) {
        let used_regs = used_regs::<Self,T,4,N>();
        let rem = remaining::<Self,T,N>();

        let &[a,b,c,d] = regs.as_ref();

        match used_regs {
            1 => {
                unsafe {
                    self.store(output.as_mut_ptr(),a);
                }
            },
            2 => {
                unsafe {
                    self.store(output.as_mut_ptr(),a);
                    self.store(output[<Self as SimdLanes<T>>::LANES..].as_mut_ptr(),b);
                }
            },
            3 => {
                unsafe {
                    self.store(output.as_mut_ptr(), a);
                    self.store(output[<Self as SimdLanes<T>>::LANES..].as_mut_ptr(), b);
                    self.store(output[(<Self as SimdLanes<T>>::LANES * 2)..].as_mut_ptr(), c)
                }
            },
            _ => ()
        }

        if rem > 0 {
            let r = match used_regs {
                0 => a,
                1 => b,
                2 => c,
                3 => d,
                _ => unsafe { <BE as SimdZero<T>>::zero() },
            };

            let offset = used_regs * <Self as SimdLanes<T>>::LANES;

            unsafe {
                self.partial_store(&mut output[offset..],r,rem)
            }
        }
    }
}
impl<BE> SimdSign<i8> for BE
    where BE: Backend + NativeBackend +
              SimdReg<i8> +
              SimdBitXor<i8> +
              SimdSub<i8,i8,i8,Lhs=<Self as SimdReg<i8>>::Reg,Rhs=<Self as SimdReg<i8>>::Reg,Output=<Self as SimdReg<i8>>::Reg> {
    type Input = <Self as SimdReg<i8>>::Reg;
    type Output = <Self as SimdReg<i8>>::Reg;
    fn sign(&self, l: <Self as SimdReg<i8>>::Reg, mask: <Self as SimdReg<i8>>::Reg) -> <Self as SimdReg<i8>>::Reg {
        unsafe { self.sub(self.bitxor(l,mask),mask) }
    }
}
impl<BE> SimdSign<i16> for BE
    where BE: Backend + NativeBackend +
              SimdReg<i16> +
              SimdBitXor<i16> +
              SimdSub<i16,i16,i16,Lhs=<Self as SimdReg<i16>>::Reg,Rhs=<Self as SimdReg<i16>>::Reg,Output=<Self as SimdReg<i16>>::Reg> {
    type Input = <Self as SimdReg<i16>>::Reg;
    type Output = <Self as SimdReg<i16>>::Reg;
    fn sign(&self, l: <Self as SimdReg<i16>>::Reg, mask: <Self as SimdReg<i16>>::Reg) -> <Self as SimdReg<i16>>::Reg {
        unsafe { self.sub(self.bitxor(l,mask),mask) }
    }
}
impl<BE> SimdSign<i32> for BE
    where BE: Backend + NativeBackend +
              SimdReg<i32> +
              SimdBitXor<i32> +
              SimdSub<i32,i32,i32,Lhs=<Self as SimdReg<i32>>::Reg,Rhs=<Self as SimdReg<i32>>::Reg,Output=<Self as SimdReg<i32>>::Reg> {
    type Input = <Self as SimdReg<i32>>::Reg;
    type Output = <Self as SimdReg<i32>>::Reg;
    fn sign(&self, l: <Self as SimdReg<i32>>::Reg, mask: <Self as SimdReg<i32>>::Reg) -> <Self as SimdReg<i32>>::Reg {
        unsafe { self.sub(self.bitxor(l,mask),mask) }
    }
}
impl<BE> SimdSign<i64> for BE
    where BE: Backend + NativeBackend +
              SimdReg<i64> +
              SimdBitXor<i64> +
              SimdSub<i64,i64,i64,Lhs=<Self as SimdReg<i64>>::Reg,Rhs=<Self as SimdReg<i64>>::Reg,Output=<Self as SimdReg<i64>>::Reg> {
    type Input = <Self as SimdReg<i64>>::Reg;
    type Output = <Self as SimdReg<i64>>::Reg;
    fn sign(&self, l: <Self as SimdReg<i64>>::Reg, mask: <Self as SimdReg<i64>>::Reg) -> <Self as SimdReg<i64>>::Reg {
        unsafe { self.sub(self.bitxor(l,mask),mask) }
    }
}
impl<BE> SimdSign<f32> for BE
    where BE: Backend + NativeBackend +
              SimdReg<f32> +
              SimdBitXor<f32> +
              SimdSub<f32,f32,f32>,
          f32: BitsBitXor<Bits=u32> {
    type Input = <Self as SimdReg<f32>>::Reg;
    type Output = <Self as SimdReg<f32>>::Reg;
    fn sign(&self, l: <Self as SimdReg<f32>>::Reg, mask: <Self as SimdReg<u32>>::Reg) -> <Self as SimdReg<f32>>::Reg {
        unsafe { self.bitxor(l,mask) }
    }
}
impl<BE> SimdSign<f64> for BE
    where BE: Backend + NativeBackend +
              SimdReg<f64> +
              SimdBitXor<f64> +
              SimdSub<f64,f64,f64>,
              f64: BitsBitXor<Bits=u64> {
    type Input = <Self as SimdReg<f64>>::Reg;
    type Output = <Self as SimdReg<f64>>::Reg;
    fn sign(&self, l: <Self as SimdReg<f64>>::Reg, mask: <Self as SimdReg<u64>>::Reg) -> <Self as SimdReg<f64>>::Reg {
        unsafe { self.bitxor(l,mask) }
    }
}
impl<T,BE,OP> SimdQueryVector<T,T,T,OP,Homogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<T> +
              SimdLanes<T> +
              SimdLoad<T> +
              SimdPartialLoad<T> +
              SimdStore<T> +
              SimdPartialStore<T>,
          T: Default + Copy,
          OP: SimdBinaryOperator<BE,T,T,Lhs=<BE as SimdReg<T>>::Reg, Rhs=<BE as SimdReg<T>>::Reg, Output=<BE as SimdReg<T>>::Reg, ScalarOutput = T>,
          (T,T,T): SupportedOperation<Kind=Homogeneous> {
    #[inline(always)]
    unsafe fn query_vector<'a,'b,const N: usize>(&self, l: VectorView<'a,T,N>, r: VectorView<'b,T,N>,operator: &OP) -> OwnedVector<T,N> {
        let mut rs = OwnedVector::from(Box::new([T::default(); N]));

        unsafe {
            let ref_l = l.as_ref();
            let ref_r = r.as_ref();
            let ref_o = rs.as_mut();

            let chunks_l = ref_l.chunks_exact(<Self as SimdLanes<T>>::LANES);
            let chunks_r = ref_r.chunks_exact(<Self as SimdLanes<T>>::LANES);
            let chunks_o = ref_o.chunks_exact_mut(<Self as SimdLanes<T>>::LANES);

            for (co,(cl,cr)) in chunks_o.zip(chunks_l.zip(chunks_r)) {
                let ra = self.load(cl.as_ptr());
                let rb = self.load(cr.as_ptr());

                let rr = operator.apply_lanes(ra,rb);

                self.store(co.as_mut_ptr(),rr);
            }

            if N % <Self as SimdLanes<T>>::LANES != 0 {
                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<T>>::LANES).remainder();
                let chunks_r_remainder = ref_r.chunks_exact(<Self as SimdLanes<T>>::LANES).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<T>>::LANES).into_remainder();

                let rl = self.partial_load(chunks_l_remainder, N % <Self as SimdLanes<T>>::LANES);
                let rr = self.partial_load(chunks_r_remainder, N % <Self as SimdLanes<T>>::LANES);

                let ro = operator.apply_lanes(rl,rr);

                self.partial_store(chunks_o_remainder, ro, N % <Self as SimdLanes<T>>::LANES);
            }

            rs
        }
    }
}
impl<SL,SR,SO,BE,OP> SimdQueryVector<SL,SR,SO,OP,Heterogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdLanes<SL> +
              SimdLanes<SR> +
              SimdLanes<SO> +
              SimdLoadSeq<SL,<OP as SimdBinaryOperator<BE,SL,SR>>::Lhs> +
              SimdLoadSeq<SR,<OP as SimdBinaryOperator<BE,SL,SR>>::Rhs> +
              SimdPartialLoadSeq<SL,<OP as SimdBinaryOperator<BE,SL,SR>>::Lhs> +
              SimdPartialLoadSeq<SR,<OP as SimdBinaryOperator<BE,SL,SR>>::Rhs> +
              SimdStoreSeq<SO,<OP as SimdBinaryOperator<BE,SL,SR>>::Output> +
              SimdPartialStoreSeq<SO,<OP as SimdBinaryOperator<BE,SL,SR>>::Output>,
              <OP as SimdBinaryOperator<BE,SL,SR>>::Lhs: RegsCount,
              <OP as SimdBinaryOperator<BE,SL,SR>>::Rhs: RegsCount,
              <OP as SimdBinaryOperator<BE,SL,SR>>::Output: RegsCount,
          SL: Copy,
          SR: Copy,
          SO: Default + Copy,
          OP: SimdBinaryOperator<BE,SL,SR,ScalarOutput = SO>,
          (SL,SR,SO): SupportedOperation<Kind=Heterogeneous> {
    #[inline(always)]
    unsafe fn query_vector<'a,'b,const N: usize>(&self, l: VectorView<'a,SL,N>, r: VectorView<'b,SR,N>,operator: &OP) -> OwnedVector<SO,N> {
        let mut rs = OwnedVector::from(Box::new([SO::default(); N]));

        unsafe {
            let ref_l = l.as_ref();
            let ref_r = r.as_ref();
            let ref_o = rs.as_mut();

            let chunks_l = ref_l.chunks_exact(<Self as SimdLanes<SL>>::LANES * OP::Lhs::REGS_COUNT);
            let chunks_r = ref_r.chunks_exact(<Self as SimdLanes<SR>>::LANES * OP::Rhs::REGS_COUNT);
            let chunks_o = ref_o.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT);

            for (co,(cl,cr)) in chunks_o.zip(chunks_l.zip(chunks_r)) {
                let ra = self.load_seq(cl.as_ptr());
                let rb = self.load_seq(cr.as_ptr());

                let rr = operator.apply_lanes(ra,rb);

                self.store_seq(co.as_mut_ptr(),rr);
            }

            if N % <Self as SimdLanes<SL>>::LANES * OP::Lhs::REGS_COUNT != 0 {
                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<SL>>::LANES * OP::Lhs::REGS_COUNT).remainder();
                let chunks_r_remainder = ref_r.chunks_exact(<Self as SimdLanes<SL>>::LANES * OP::Rhs::REGS_COUNT).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<SL>>::LANES * OP::Output::REGS_COUNT).into_remainder();

                let rl = self.partial_load_seq::<N>(chunks_l_remainder);
                let rr = self.partial_load_seq::<N>(chunks_r_remainder);

                let ro = operator.apply_lanes(rl,rr);

                self.partial_store_seq::<N>(chunks_o_remainder, ro);
            }

            rs
        }
    }
}
impl<SL,SR,SO,BE,OP> SimdQueryVector<SL,SR,SO,OP,Widen> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdLanes<SL> +
              SimdLanes<SR> +
              SimdLanes<SO> +
              SimdLoad<SL> +
              SimdLoad<SR> +
              SimdPartialLoad<SL> +
              SimdPartialLoad<SR> +
              SimdStoreSeq<SO,<OP as SimdBinaryOperator<BE,SL,SR>>::Output> +
              SimdPartialStoreSeq<SO,<OP as SimdBinaryOperator<BE,SL,SR>>::Output>,
          <OP as SimdBinaryOperator<BE,SL,SR>>::Output: RegsCount,
          SL: Copy,
          SR: Copy,
          SO: Default + Copy,
          OP: SimdBinaryOperator<BE,SL,SR,Lhs=<Self as SimdReg<SL>>::Reg,Rhs=<Self as SimdReg<SR>>::Reg,ScalarOutput = SO>,
          (SL,SR,SO): SupportedOperation<Kind=Widen> {
    #[inline(always)]
    unsafe fn query_vector<'a,'b,const N: usize>(&self, l: VectorView<'a,SL,N>, r: VectorView<'b,SR,N>,operator: &OP) -> OwnedVector<SO,N> {
        let mut rs = OwnedVector::from(Box::new([SO::default(); N]));

        unsafe {
            let ref_l = l.as_ref();
            let ref_r = r.as_ref();
            let ref_o = rs.as_mut();

            let chunks_l = ref_l.chunks_exact(<Self as SimdLanes<SL>>::LANES);
            let chunks_r = ref_r.chunks_exact(<Self as SimdLanes<SR>>::LANES);
            let chunks_o = ref_o.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT);

            for (co,(cl,cr)) in chunks_o.zip(chunks_l.zip(chunks_r)) {
                let ra = self.load(cl.as_ptr());
                let rb = self.load(cr.as_ptr());

                let rr = operator.apply_lanes(ra,rb);

                self.store_seq(co.as_mut_ptr(),rr);
            }

            if N % <Self as SimdLanes<SL>>::LANES != 0 {
                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<SL>>::LANES).remainder();
                let chunks_r_remainder = ref_r.chunks_exact(<Self as SimdLanes<SL>>::LANES).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<SL>>::LANES * OP::Output::REGS_COUNT).into_remainder();

                let rl = self.partial_load(chunks_l_remainder, N % <Self as SimdLanes<SL>>::LANES);
                let rr = self.partial_load(chunks_r_remainder, N % <Self as SimdLanes<SR>>::LANES);

                let ro = operator.apply_lanes(rl,rr);

                self.partial_store_seq::<N>(chunks_o_remainder, ro);
            }

            rs
        }
    }
}
impl<T,BE,OP> SimdQueryAssignVector<T,T,OP,Homogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<T> +
              SimdLanes<T> +
              SimdLoad<T> +
              SimdStore<T> +
              SimdPartialLoad<T> +
              SimdPartialStore<T>,
      T: Copy,
      OP: SimdBinaryOperator<BE,T,T,ScalarOutput = T,Lhs=<Self as SimdReg<T>>::Reg,Rhs=<Self as SimdReg<T>>::Reg,Output=<Self as SimdReg<T>>::Reg>,
      (T,T,T): SupportedOperation<Kind=Homogeneous> {
    #[inline(always)]
    unsafe fn query_assign_vector<'a,'b,const N: usize>(&self, l: VectorMutView<'a,T,N>, r: VectorView<'b,T,N>,operator: &OP) {
        unsafe {
            let mut l = l;

            let ref_l = l.as_mut();
            let ref_r = r.as_ref();

            let chunks_l = ref_l.chunks_exact_mut(<Self as SimdLanes<T>>::LANES);
            let chunks_r = ref_r.chunks_exact(<Self as SimdLanes<T>>::LANES);

            for (cl,cr) in chunks_l.zip(chunks_r) {
                let ra = self.load(cl.as_ptr());
                let rb = self.load(cr.as_ptr());

                let rr = operator.apply_lanes(ra,rb);

                self.store(cl.as_mut_ptr(),rr);
            }

            if N % <Self as SimdLanes<T>>::LANES != 0 {
                let chunks_l_remainder = ref_l.chunks_exact_mut(<Self as SimdLanes<T>>::LANES).into_remainder();
                let chunks_r_remainder = ref_r.chunks_exact(<Self as SimdLanes<T>>::LANES).remainder();

                let ra = self.partial_load(chunks_l_remainder,N % <Self as SimdLanes<T>>::LANES);
                let rb = self.partial_load(chunks_r_remainder,N % <Self as SimdLanes<T>>::LANES);

                let rr = operator.apply_lanes(ra,rb);

                self.partial_store(chunks_l_remainder,rr,N % <Self as SimdLanes<T>>::LANES);
            }
        }
    }
}
impl<SL,SR,BE,OP> SimdQueryAssignVector<SL,SR,OP,Heterogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdLanes<SL> +
              SimdLanes<SR> +
              SimdLoadSeq<SL,OP::Lhs> +
              SimdLoadSeq<SR,OP::Rhs> +
              SimdStoreSeq<SL,OP::Output> +
              SimdPartialLoadSeq<SL,<OP as SimdBinaryOperator<Self,SL,SR>>::Lhs> +
              SimdPartialLoadSeq<SR,<OP as SimdBinaryOperator<Self,SL,SR>>::Rhs> +
              SimdPartialStoreSeq<SL,<OP as SimdBinaryOperator<Self,SL,SR>>::Output>,
              SL: Copy,
              SR: Copy,
              OP: SimdBinaryOperator<BE,SL,SR,ScalarOutput = SL>,
              OP::Output: RegsCount,
              (SL,SR,SL): SupportedOperation<Kind=Heterogeneous> {
    #[inline(always)]
    unsafe fn query_assign_vector<'a,'b,const N: usize>(&self, l: VectorMutView<'a,SL,N>, r: VectorView<'b,SR,N>,operator: &OP) {
        unsafe {
            let mut l = l;

            let ref_l = l.as_mut();
            let ref_r = r.as_ref();

            let chunks_l = ref_l.chunks_exact_mut(<Self as SimdLanes<SL>>::LANES * OP::Output::REGS_COUNT);
            let chunks_r = ref_r.chunks_exact(<Self as SimdLanes<SL>>::LANES * OP::Output::REGS_COUNT);

            for (cl,cr) in chunks_l.zip(chunks_r) {
                let ra = self.load_seq(cl.as_ptr());
                let rb = self.load_seq(cr.as_ptr());

                let rr = operator.apply_lanes(ra,rb);

                self.store_seq(cl.as_mut_ptr(),rr);
            }

            if N % <Self as SimdLanes<SL>>::LANES * OP::Output::REGS_COUNT != 0 {
                let chunks_l_remainder = ref_l.chunks_exact_mut(<Self as SimdLanes<SL>>::LANES * OP::Output::REGS_COUNT).into_remainder();
                let chunks_r_remainder = ref_r.chunks_exact(<Self as SimdLanes<SL>>::LANES * OP::Output::REGS_COUNT).remainder();

                let ra = self.partial_load_seq::<N>(chunks_l_remainder);
                let rb = self.partial_load_seq::<N>(chunks_r_remainder);

                let rr = operator.apply_lanes(ra,rb);

                self.partial_store_seq::<N>(chunks_l_remainder,rr);
            }
        }
    }
}
impl<T,BE,OP> SimdScalarQueryVector<T,T,T,OP,Homogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<T> +
              SimdLanes<T> +
              SimdCols<T> +
              SimdLoad<T> +
              SimdPartialLoad<T> +
              SimdStore<T> +
              SimdPartialStore<T> +
              SimdScalarQueryVectorInto<T,T,T,OP,Homogeneous>,
          T: Default + Copy,
          OP: SimdUnaryOperator<BE,T,Input=<Self as SimdReg<T>>::Reg,Output=<Self as SimdReg<T>>::Reg,ScalarOutput = T>,
          (T,T,T): SupportedOperation<Kind=Homogeneous> {
    #[inline(always)]
    unsafe fn scalar_query_vector<'a,'b,const N: usize>(&self, l: VectorView<'a,T,N>,operator: &OP) -> OwnedVector<T,N> {
        let mut acc = OwnedVector::from(Box::new([T::default(); N]));
        {
            let rs = &mut acc;

            unsafe { self.scalar_query_vector_into(&l,rs.into(),operator) };
        }

        acc
    }
}
impl<SL,SR,SO,BE,OP> SimdScalarQueryVector<SL,SR,SO,OP,Widen> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdLanes<SL> +
              SimdLanes<SR> +
              SimdLanes<SO> +
              SimdCols<SL> +
              SimdLoad<SL> +
              SimdLoad<SR> +
              SimdPartialLoad<SL> +
              SimdPartialLoad<SR> +
              SimdStoreSeq<SO,<OP as SimdUnaryOperator<BE,SL>>::Output> +
              SimdPartialStoreSeq<SO,<OP as SimdUnaryOperator<BE,SL>>::Output> +
              SimdScalarQueryVectorInto<SL,SR,SO,OP,Widen>,
              <OP as SimdUnaryOperator<BE,SL>>::Output: RegsCount,
          SL: Copy,
          SR: Copy,
          SO: Default + Copy,
          OP: SimdUnaryOperator<BE,SL,Input=<Self as SimdReg<SL>>::Reg,ScalarOutput = SO>,
          (SL,SR,SO): SupportedOperation<Kind=Widen> {
    #[inline(always)]
    unsafe fn scalar_query_vector<const N: usize>(&self, l: VectorView<'_,SL,N>,operator: &OP) -> OwnedVector<SO,N> {
        let mut acc = OwnedVector::from(Box::new([SO::default(); N]));

        {
            let rs = &mut acc;

            unsafe { self.scalar_query_vector_into(&l,rs.into(),operator) };
        }

        acc
    }
}
impl<T,BE,OP> SimdScalarQueryVectorInto<T,T,T,OP,Homogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<T> +
              SimdLanes<T> +
              SimdCols<T> +
              SimdLoad<T> +
              SimdPartialLoad<T> +
              SimdStore<T> +
              SimdPartialStore<T>,
          T: Default + Copy,
          OP: SimdUnaryOperator<BE,T,Input=<Self as SimdReg<T>>::Reg,Output=<Self as SimdReg<T>>::Reg,ScalarOutput = T>,
          (T,T,T): SupportedOperation<Kind=Homogeneous> {
    #[inline(always)]
    unsafe fn scalar_query_vector_into<'a,const N: usize>(&self, l: &VectorView<'_,T,N>, acc: VectorMutView<'a,T,N>, operator: &OP) {
        let mut rs = acc;

        unsafe {
            {
                let ref_l = l.as_ref();
                let ref_o = rs.as_mut();

                let chunks_l = ref_l.chunks_exact(<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS);
                let chunks_o = ref_o.chunks_exact_mut(<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS);

                for (co, cl) in chunks_o.zip(chunks_l) {
                    for (co, cl) in co.chunks_exact_mut(<Self as SimdLanes<T>>::LANES).zip(
                        cl.chunks_exact(<Self as SimdLanes<T>>::LANES)
                    ) {
                        let rl = self.load(cl.as_ptr());

                        let rr = operator.apply_lanes(rl);

                        self.store(co.as_mut_ptr(), rr);
                    }
                }
            }

            if N % (<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS) != 0 {
                let ref_l = l.as_ref();
                let ref_o = rs.as_mut();

                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS).into_remainder();

                for (co,cl) in chunks_o_remainder.chunks_exact_mut(
                    <Self as SimdLanes<T>>::LANES).zip(
                    chunks_l_remainder.chunks_exact(<Self as SimdLanes<T>>::LANES)
                ) {
                    let rl = self.load(cl.as_ptr());

                    let rr = operator.apply_lanes(rl);

                    self.store(co.as_mut_ptr(), rr);
                }

                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<T>>::LANES).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<T>>::LANES).into_remainder();

                let rl = self.partial_load(chunks_l_remainder, N % <Self as SimdLanes<T>>::LANES);

                let ro = operator.apply_lanes(rl);

                self.partial_store(chunks_o_remainder,ro,N % <Self as SimdLanes<T>>::LANES);
            }
        }
    }
}
impl<SL,SR,SO,BE,OP> SimdScalarQueryVectorInto<SL,SR,SO,OP,Widen> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdLanes<SL> +
              SimdLanes<SR> +
              SimdLanes<SO> +
              SimdCols<SL> +
              SimdLoad<SL> +
              SimdLoad<SR> +
              SimdPartialLoad<SL> +
              SimdPartialLoad<SR> +
              SimdStoreSeq<SO,<OP as SimdUnaryOperator<BE,SL>>::Output> +
              SimdPartialStoreSeq<SO,<OP as SimdUnaryOperator<BE,SL>>::Output>,
          <OP as SimdUnaryOperator<BE,SL>>::Output: RegsCount,
          SL: Copy,
          SR: Copy,
          SO: Default + Copy,
          OP: SimdUnaryOperator<BE,SL,Input=<Self as SimdReg<SL>>::Reg,ScalarOutput = SO>,
          (SL,SR,SO): SupportedOperation<Kind=Widen> {
    #[inline(always)]
    unsafe fn scalar_query_vector_into<'a,const N: usize>(&self, l: &VectorView<'_,SL,N>, acc: VectorMutView<'a,SO,N>, operator: &OP) {
        let mut rs = acc;

        unsafe {
            {
                let ref_l = l.as_ref();
                let ref_o = rs.as_mut();

                let chunks_l = ref_l.chunks_exact(<Self as SimdLanes<SL>>::LANES * <Self as SimdCols<SL>>::COLS);
                let chunks_o = ref_o.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT * <Self as SimdCols<SL>>::COLS);

                for (co, cl) in chunks_o.zip(chunks_l) {
                    for (co, cl) in co.chunks_exact_mut(
                        <Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT).zip(
                        cl.chunks_exact(<Self as SimdLanes<SL>>::LANES)
                    ) {
                        let rl = self.load(cl.as_ptr());

                        let rr = operator.apply_lanes(rl);

                        self.store_seq(co.as_mut_ptr(), rr);
                    }
                }
            }

            if N % (<Self as SimdLanes<SL>>::LANES * <Self as SimdCols<SL>>::COLS) != 0 {
                let ref_l = l.as_ref();
                let ref_o = rs.as_mut();

                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<SL>>::LANES * <Self as SimdCols<SL>>::COLS).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<SL>>::LANES * OP::Output::REGS_COUNT * <Self as SimdCols<SL>>::COLS).into_remainder();

                for (co,cl) in chunks_o_remainder.chunks_exact_mut(
                    <Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT).zip(
                    chunks_l_remainder.chunks_exact(<Self as SimdLanes<SL>>::LANES)
                ) {
                    let rl = self.load(cl.as_ptr());

                    let rr = operator.apply_lanes(rl);

                    self.store_seq(co.as_mut_ptr(), rr);
                }

                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<SL>>::LANES).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<SL>>::LANES * OP::Output::REGS_COUNT).into_remainder();

                let rl = self.partial_load(chunks_l_remainder, N % <Self as SimdLanes<SL>>::LANES);

                let ro = operator.apply_lanes(rl);

                self.partial_store_seq::<N>(chunks_o_remainder,ro);
            }
        }
    }
}
impl<T,BE,OP> SimdScalarQueryAssignVector<T,T,OP,Homogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<T> +
              SimdLanes<T> +
              SimdCols<T> +
              SimdLoad<T> +
              SimdPartialLoad<T> +
              SimdStore<T> +
              SimdPartialStore<T>,
          T: Default + Copy,
          OP: SimdUnaryOperator<BE,T,Input=<Self as SimdReg<T>>::Reg,Output=<Self as SimdReg<T>>::Reg,ScalarOutput = T>,
          (T,T,T): SupportedOperation<Kind=Homogeneous> {
    #[inline(always)]
    unsafe fn scalar_query_assign_vector<'a,const N: usize>(&self, l: VectorMutView<'a,T,N>,operator: &OP) {
        let mut l = l;

        let ref_l = l.as_mut();

        unsafe {
            {
                let chunks_o = ref_l.chunks_exact_mut(<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS);

                for cl in chunks_o {
                    for cl in cl.chunks_exact_mut(<Self as SimdLanes<T>>::LANES) {
                        let rl = self.load(cl.as_ptr());

                        let rr = operator.apply_lanes(rl);

                        self.store(cl.as_mut_ptr(), rr);
                    }
                }
            }

            if N % (<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS) != 0 {
                {
                    let chunks_o_remainder = ref_l.chunks_exact_mut(<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS).into_remainder();

                    for cl in chunks_o_remainder.chunks_exact_mut(<Self as SimdLanes<T>>::LANES) {
                        let rl = self.load(cl.as_ptr());

                        let rr = operator.apply_lanes(rl);

                        self.store(cl.as_mut_ptr(), rr);
                    }
                }

                {
                    let ref_l = l.as_mut();

                    let chunks_l_remainder = ref_l.chunks_exact_mut(<Self as SimdLanes<T>>::LANES).into_remainder();

                    let rl = self.partial_load(chunks_l_remainder, N % <Self as SimdLanes<T>>::LANES);

                    let rr = operator.apply_lanes(rl);

                    self.partial_store(chunks_l_remainder,rr,N % <Self as SimdLanes<T>>::LANES);
                }
            }
        }
    }
}
impl<T,BE,OP> SimdUnaryQueryVector<T,T,OP,Homogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<T> +
              SimdLanes<T> +
              SimdCols<T> +
              SimdLoad<T> +
              SimdPartialLoad<T> +
              SimdStore<T> +
              SimdPartialStore<T>,
          T: Default + Copy,
          OP: SimdUnaryOperator<BE,T,Input=<Self as SimdReg<T>>::Reg,Output=<Self as SimdReg<T>>::Reg,ScalarOutput = T>,
          (T,T): SupportedOperation<Kind=Homogeneous> {
    #[inline(always)]
    unsafe fn unary_query_vector<const N: usize>(&self, l: VectorView<'_,T,N>,operator: &OP) -> OwnedVector<T,N> {
        let mut rs = OwnedVector::from(Box::new([T::default(); N]));

        unsafe {
            {
                let ref_l = l.as_ref();
                let ref_o = rs.as_mut();

                let chunks_l = ref_l.chunks_exact(<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS);
                let chunks_o = ref_o.chunks_exact_mut(<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS);

                for (co, cl) in chunks_o.zip(chunks_l) {
                    for (co, cl) in co.chunks_exact_mut(<Self as SimdLanes<T>>::LANES).zip(
                        cl.chunks_exact(<Self as SimdLanes<T>>::LANES)
                    ) {
                        let rl = self.load(cl.as_ptr());

                        let rr = operator.apply_lanes(rl);

                        self.store(co.as_mut_ptr(), rr);
                    }
                }
            }

            if N % (<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS) != 0 {
                let ref_l = l.as_ref();
                let ref_o = rs.as_mut();

                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<T>>::LANES * <Self as SimdCols<T>>::COLS).into_remainder();

                for (co,cl) in chunks_o_remainder.chunks_exact_mut(
                    <Self as SimdLanes<T>>::LANES).zip(
                    chunks_l_remainder.chunks_exact(<Self as SimdLanes<T>>::LANES)
                ) {
                    let rl = self.load(cl.as_ptr());

                    let rr = operator.apply_lanes(rl);

                    self.store(co.as_mut_ptr(), rr);
                }

                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<T>>::LANES).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<T>>::LANES).into_remainder();

                let rl = self.partial_load(chunks_l_remainder, N % <Self as SimdLanes<T>>::LANES);

                let ro = operator.apply_lanes(rl);

                self.partial_store(chunks_o_remainder,ro,N % <Self as SimdLanes<T>>::LANES);
            }
        }

        rs
    }
}
impl<SI,SO,BE,OP> SimdUnaryQueryVector<SI,SO,OP,Widen> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SI> +
              SimdReg<SO> +
              SimdReg<SI> +
              SimdLanes<SI> +
              SimdLanes<SO> +
              SimdCols<SI> +
              SimdCols<SO> +
              SimdLoad<SI> +
              SimdPartialLoad<SI> +
              SimdStoreSeq<SO,<OP as SimdUnaryOperator<BE,SI>>::Output> +
              SimdPartialStoreSeq<SO,<OP as SimdUnaryOperator<BE,SI>>::Output>,
          SO: Default + Copy,
          OP: SimdUnaryOperator<BE,SI,Input=<Self as SimdReg<SI>>::Reg,ScalarOutput = SO>,
          <OP as SimdUnaryOperator<BE,SI>>::Output: RegsCount,
          (SI,SO): SupportedOperation<Kind=Widen> {
    #[inline(always)]
    unsafe fn unary_query_vector<const N: usize>(&self, l: VectorView<'_,SI,N>,operator: &OP) -> OwnedVector<SO,N> {
        let mut rs = OwnedVector::from(Box::new([SO::default(); N]));

        unsafe {
            {
                let ref_l = l.as_ref();
                let ref_o = rs.as_mut();

                let chunks_l = ref_l.chunks_exact(<Self as SimdLanes<SI>>::LANES * <Self as SimdCols<SI>>::COLS);
                let chunks_o = ref_o.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT * <Self as SimdCols<SI>>::COLS);

                for (co, cl) in chunks_o.zip(chunks_l) {
                    for (co, cl) in co.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT).zip(
                        cl.chunks_exact(<Self as SimdLanes<SI>>::LANES)
                    ) {
                        let rl = self.load(cl.as_ptr());

                        let rr = operator.apply_lanes(rl);

                        self.store_seq(co.as_mut_ptr(), rr);
                    }
                }
            }

            if N % (<Self as SimdLanes<SI>>::LANES * <Self as SimdCols<SI>>::COLS) != 0 {
                let ref_l = l.as_ref();
                let ref_o = rs.as_mut();

                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<SI>>::LANES * <Self as SimdCols<SI>>::COLS).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT * <Self as SimdCols<SI>>::COLS).into_remainder();

                for (co,cl) in chunks_o_remainder.chunks_exact_mut(
                    <Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT).zip(
                    chunks_l_remainder.chunks_exact(<Self as SimdLanes<SI>>::LANES)
                ) {
                    let rl = self.load(cl.as_ptr());

                    let rr = operator.apply_lanes(rl);

                    self.store_seq(co.as_mut_ptr(), rr);
                }

                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<SI>>::LANES).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT).into_remainder();

                let rl = self.partial_load(chunks_l_remainder, N % <Self as SimdLanes<SI>>::LANES);

                let ro = operator.apply_lanes(rl);

                self.partial_store_seq::<N>(chunks_o_remainder,ro);
            }
        }

        rs
    }
}
impl<SI,SO,BE,OP> SimdUnaryQueryVector<SI,SO,OP,Heterogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SI> +
              SimdReg<SO> +
              SimdReg<SI> +
              SimdLanes<SI> +
              SimdLanes<SO> +
              SimdCols<SI> +
              SimdCols<SO> +
              SimdLoadSeq<SI,<OP as SimdUnaryOperator<BE,SI>>::Input> +
              SimdPartialLoadSeq<SI,<OP as SimdUnaryOperator<BE,SI>>::Input> +
              SimdStoreSeq<SO,<OP as SimdUnaryOperator<BE,SI>>::Output> +
              SimdPartialStoreSeq<SO,<OP as SimdUnaryOperator<BE,SI>>::Output>,
      SO: Default + Copy,
      OP: SimdUnaryOperator<BE,SI,ScalarOutput = SO>,
      <OP as SimdUnaryOperator<BE,SI>>::Input: RegsCount,
      <OP as SimdUnaryOperator<BE,SI>>::Output: RegsCount,
      (SI,SO): SupportedOperation<Kind=Heterogeneous> {
    #[inline(always)]
    unsafe fn unary_query_vector<const N: usize>(&self, l: VectorView<'_,SI,N>,operator: &OP) -> OwnedVector<SO,N> {
        let mut rs = OwnedVector::from(Box::new([SO::default(); N]));

        unsafe {
            {
                let ref_l = l.as_ref();
                let ref_o = rs.as_mut();

                let chunks_l = ref_l.chunks_exact(<Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT * <Self as SimdCols<SI>>::COLS);
                let chunks_o = ref_o.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT * <Self as SimdCols<SI>>::COLS);

                for (co, cl) in chunks_o.zip(chunks_l) {
                    for (co, cl) in co.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT).zip(
                        cl.chunks_exact(<Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT)
                    ) {
                        let rl = self.load_seq(cl.as_ptr());

                        let rr = operator.apply_lanes(rl);

                        self.store_seq(co.as_mut_ptr(), rr);
                    }
                }
            }

            if N % (<Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT * <Self as SimdCols<SI>>::COLS) != 0 {
                let ref_l = l.as_ref();
                let ref_o = rs.as_mut();

                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT * <Self as SimdCols<SI>>::COLS).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT * <Self as SimdCols<SI>>::COLS).into_remainder();

                for (co,cl) in chunks_o_remainder.chunks_exact_mut(
                    <Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT).zip(
                    chunks_l_remainder.chunks_exact(<Self as SimdLanes<SI>>::LANES)
                ) {
                    let rl = self.load_seq(cl.as_ptr());

                    let rr = operator.apply_lanes(rl);

                    self.store_seq(co.as_mut_ptr(), rr);
                }

                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<SI>>::LANES).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT).into_remainder();

                let rl = self.partial_load_seq::<N>(chunks_l_remainder);

                let ro = operator.apply_lanes(rl);

                self.partial_store_seq::<N>(chunks_o_remainder,ro);
            }
        }

        rs
    }
}
impl<SI,SO,BE,OP> SimdUnaryQueryVector<SI,SO,OP,Narrow> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SI> +
              SimdReg<SO> +
              SimdReg<SI> +
              SimdLanes<SI> +
              SimdLanes<SO> +
              SimdCols<SI> +
              SimdCols<SO> +
              SimdLoadSeq<SI,<OP as SimdUnaryOperator<BE,SI>>::Input> +
              SimdPartialLoadSeq<SI,<OP as SimdUnaryOperator<BE,SI>>::Input> +
              SimdStore<SO> +
              SimdPartialStore<SO>,
          SO: Default + Copy,
          OP: SimdUnaryOperator<BE,SI,Output=<BE as SimdReg<SO>>::Reg,ScalarOutput = SO>,
          <OP as SimdUnaryOperator<BE,SI>>::Input: RegsCount,
          (SI,SO): SupportedOperation<Kind=Narrow> {
    #[inline(always)]
    unsafe fn unary_query_vector<const N: usize>(&self, l: VectorView<'_,SI,N>,operator: &OP) -> OwnedVector<SO,N> {
        let mut rs = OwnedVector::from(Box::new([SO::default(); N]));

        unsafe {
            {
                let ref_l = l.as_ref();
                let ref_o = rs.as_mut();

                let chunks_l = ref_l.chunks_exact(<Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT * <Self as SimdCols<SI>>::COLS);
                let chunks_o = ref_o.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * <Self as SimdCols<SI>>::COLS);

                for (co, cl) in chunks_o.zip(chunks_l) {
                    for (co, cl) in co.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES).zip(
                        cl.chunks_exact(<Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT)
                    ) {
                        let rl = self.load_seq(cl.as_ptr());

                        let rr = operator.apply_lanes(rl);

                        self.store(co.as_mut_ptr(), rr);
                    }
                }
            }

            if N % (<Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT * <Self as SimdCols<SI>>::COLS) != 0 {
                let ref_l = l.as_ref();
                let ref_o = rs.as_mut();

                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT * <Self as SimdCols<SI>>::COLS).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * <Self as SimdCols<SI>>::COLS).into_remainder();

                for (co,cl) in chunks_o_remainder.chunks_exact_mut(
                    <Self as SimdLanes<SO>>::LANES).zip(
                    chunks_l_remainder.chunks_exact(<Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT)
                ) {
                    let rl = self.load_seq(cl.as_ptr());

                    let rr = operator.apply_lanes(rl);

                    self.store(co.as_mut_ptr(), rr);
                }

                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES).into_remainder();

                let rl = self.partial_load_seq::<N>(chunks_l_remainder);

                let ro = operator.apply_lanes(rl);

                self.partial_store(chunks_o_remainder,ro, N % <Self as SimdLanes<SO>>::LANES);
            }
        }

        rs
    }
}
impl<T,BE,OP> SimdBitOpQueryVector<T,OP> for BE
    where BE: Backend + NativeBackend +
              SimdReg<T> +
              SimdLanes<T> +
              SimdLoad<T> +
              SimdLoad<<BE as SimdReg<T>>::Bits> +
              SimdPartialLoad<T> +
              SimdPartialLoad<<BE as SimdReg<T>>::Bits> +
              SimdStore<T> +
              SimdPartialStore<T>,
          T: Default + Copy,
          OP: SimdBinaryOperator<BE,T,<BE as SimdReg<T>>::Bits,Lhs=<BE as SimdReg<T>>::Reg, Rhs=<BE as SimdReg<<Self as SimdReg<T>>::Bits>>::Reg, Output=<BE as SimdReg<T>>::Reg, ScalarOutput = T> {
    #[inline(always)]
    unsafe fn bitop_query_vector<const N: usize>(&self, l: VectorView<'_,T,N>, r: VectorView<'_,<Self as SimdReg<T>>::Bits,N>,operator: &OP) -> OwnedVector<T,N> {
        let mut rs = OwnedVector::from(Box::new([T::default(); N]));

        unsafe {
            let ref_l = l.as_ref();
            let ref_r = r.as_ref();
            let ref_o = rs.as_mut();

            let chunks_l = ref_l.chunks_exact(<Self as SimdLanes<T>>::LANES);
            let chunks_r = ref_r.chunks_exact(<Self as SimdLanes<T>>::LANES);
            let chunks_o = ref_o.chunks_exact_mut(<Self as SimdLanes<T>>::LANES);

            for (co,(cl,cr)) in chunks_o.zip(chunks_l.zip(chunks_r)) {
                let ra = self.load(cl.as_ptr());
                let rb = self.load(cr.as_ptr());

                let rr = operator.apply_lanes(ra,rb);

                self.store(co.as_mut_ptr(),rr);
            }

            if N % <Self as SimdLanes<T>>::LANES != 0 {
                let chunks_l_remainder = ref_l.chunks_exact(<Self as SimdLanes<T>>::LANES).remainder();
                let chunks_r_remainder = ref_r.chunks_exact(<Self as SimdLanes<T>>::LANES).remainder();
                let chunks_o_remainder = ref_o.chunks_exact_mut(<Self as SimdLanes<T>>::LANES).into_remainder();

                let rl = self.partial_load(chunks_l_remainder, N % <Self as SimdLanes<T>>::LANES);
                let rr = self.partial_load(chunks_r_remainder, N % <Self as SimdLanes<T>>::LANES);

                let ro = operator.apply_lanes(rl,rr);

                self.partial_store(chunks_o_remainder, ro, N % <Self as SimdLanes<T>>::LANES);
            }

            rs
        }
    }
}
impl<BE,OP,SL,SR,SO> SimdCombinationQueryVectorKernel<OP,SL,SR,SO> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdLoadSeq<SL,<OP as SimdBinaryOperator<Self,SL,SR>>::Lhs> +
              SimdLoadSeq<SR,<OP as SimdBinaryOperator<Self,SL,SR>>::Rhs> +
              SimdStoreSeq<SO,<OP as SimdBinaryOperator<Self,SL,SR>>::Output> +
              SimdPartialLoadSeq<SL,<OP as SimdBinaryOperator<Self,SL,SR>>::Lhs> +
              SimdPartialLoadSeq<SR,<OP as SimdBinaryOperator<Self,SL,SR>>::Rhs> +
              SimdPartialStoreSeq<SO,<OP as SimdBinaryOperator<Self,SL,SR>>::Output>,
          OP: SimdBinaryOperator<Self,SL,SR, ScalarOutput = SO>,
          SL: Copy,
          SR: Copy,
          SO: Default + Copy {
    #[inline(always)]
    fn combination_query_vector_kernel<'a, 'b, const N: usize, const LANES: usize>(
        &self, l: VectorView<'a, SL, N>, r: VectorView<'b, SR, N>, operator: OP
    ) -> OwnedVector<SO, N> {
        let mut rs = OwnedVector::from(Box::new([SO::default(); N]));

        unsafe {
            let ref_l = l.as_ref();
            let ref_r = r.as_ref();
            let ref_o = rs.as_mut();

            let chunks_l = ref_l.chunks_exact(LANES);
            let chunks_r = ref_r.chunks_exact(LANES);
            let chunks_o = ref_o.chunks_exact_mut(LANES);

            for (co,(cl,cr)) in chunks_o.zip(chunks_l.zip(chunks_r)) {
                let ra = self.load_seq(cl.as_ptr());
                let rb = self.load_seq(cr.as_ptr());

                let rr = operator.apply_lanes(ra,rb);

                self.store_seq(co.as_mut_ptr(),rr);
            }

            let chuks_l_remainder = ref_l.chunks_exact(LANES).remainder();
            let chuks_r_remainder = ref_r.chunks_exact(LANES).remainder();
            let chuks_o_remainder = ref_o.chunks_exact_mut(LANES).into_remainder();

            if N % LANES != 0 {
                let ra = self.partial_load_seq::<N>(chuks_l_remainder);
                let rb = self.partial_load_seq::<N>(chuks_r_remainder);

                let rr = operator.apply_lanes(ra,rb);

                self.partial_store_seq::<N>(chuks_o_remainder,rr);
            }

            rs
        }
    }
}
impl<BE,OP,SI,SO> SimdUnaryCombinationQueryVectorKernel<OP,SI,SO> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SI> +
              SimdReg<SO> +
              SimdLoadSeq<SI,<OP as SimdUnaryOperator<Self,SI>>::Input> +
              SimdStoreSeq<SO,<OP as SimdUnaryOperator<Self,SI>>::Output> +
              SimdPartialLoadSeq<SI,<OP as SimdUnaryOperator<Self,SI>>::Input> +
              SimdPartialStoreSeq<SO,<OP as SimdUnaryOperator<Self,SI>>::Output>,
          OP: SimdUnaryOperator<Self,SI,ScalarOutput = SO>,
          SI: Copy,
          SO: Default + Copy {
    #[inline(always)]
    fn unary_combination_query_vector_kernel<'a, const N: usize, const LANES: usize>(
        &self, l: VectorView<'a, SI, N>, operator: OP
    ) -> OwnedVector<SO, N> {
        let mut rs = OwnedVector::from(Box::new([SO::default(); N]));

        unsafe {
            let ref_l = l.as_ref();
            let ref_o = rs.as_mut();

            let chunks_l = ref_l.chunks_exact(LANES);
            let chunks_o = ref_o.chunks_exact_mut(LANES);

            for (co,cl) in chunks_o.zip(chunks_l) {
                let ra = self.load_seq(cl.as_ptr());

                let rr = operator.apply_lanes(ra);

                self.store_seq(co.as_mut_ptr(),rr);
            }

            let chuks_l_remainder = ref_l.chunks_exact(LANES).remainder();
            let chuks_o_remainder = ref_o.chunks_exact_mut(LANES).into_remainder();

            if N % LANES != 0 {
                let ra = self.partial_load_seq::<N>(chuks_l_remainder);

                let rr = operator.apply_lanes(ra);

                self.partial_store_seq::<N>(chuks_o_remainder,rr);
            }

            rs
        }
    }
}
impl<BE,OP,T> SimdQueryAssignMatrix<T,T,OP,Homogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<T> +
              SimdLanes<T> +
              SimdRows<T> +
              SimdMask<T> +
              SimdLoad<T> +
              SimdPartialLoad<T> +
              SimdStore<T> +
              SimdPartialStore<T>,
          T: Default + Add<Output=T> + Copy,
          OP: SimdBinaryOperator<BE,T,T,Lhs=<BE as SimdReg<T>>::Reg,Rhs=<BE as SimdReg<T>>::Reg,Output=<BE as SimdReg<T>>::Reg>,
          (T,T): SupportedOperation<Kind=Homogeneous> {
    #[inline(always)]
    unsafe fn query_assign_matrix<'a,const N: usize,const M: usize>(&self, l: MatrixMutView<'a,T,N,M>, r: MatrixView<'_,T,N,M>, operator:&OP) {
        unsafe {
            let mut l = l;
            let ref_l = l.as_mut();
            let ref_r = r.as_ref();

            let chunks_l = ref_l.chunks_exact_mut(M);
            let chunks_r = ref_r.chunks_exact(M);

            for (cl,cr) in chunks_l.zip(chunks_r) {
                let chunks_l = cl.chunks_exact_mut(<Self as SimdLanes<T>>::LANES);
                let chunks_r = cr.chunks_exact(<Self as SimdLanes<T>>::LANES);

                for (cl,cr) in chunks_l.zip(chunks_r) {
                    let ra = self.load(cl.as_ptr());
                    let rb = self.load(cr.as_ptr());

                    let rr = operator.apply_lanes(ra,rb);

                    self.store(cl.as_mut_ptr(),rr);
                }

                if M % <Self as SimdLanes<T>>::LANES != 0 {
                    let chunks_l_remainder = cl.chunks_exact_mut(<Self as SimdLanes<T>>::LANES).into_remainder();
                    let chunks_r_remainder = cr.chunks_exact(<Self as SimdLanes<T>>::LANES).remainder();

                    let ra = self.partial_load(chunks_l_remainder, M % <Self as SimdLanes<T>>::LANES);
                    let rb = self.partial_load(chunks_r_remainder, M % <Self as SimdLanes<T>>::LANES);

                    let rr = operator.apply_lanes(ra,rb);

                    self.partial_store(chunks_l_remainder,rr, M % <Self as SimdLanes<T>>::LANES);
                }
            }
        }
    }
}
impl<T,OP,BE> SimdScalarQueryMatrix<T,T,T,OP,Homogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<T> +
              SimdLanes<T> +
              SimdSplat<T> +
              SimdLoad<T> +
              SimdPartialLoad<T> +
              SimdStore<T> +
              SimdPartialStore<T>,
              T: Default + Mul<T,Output=T> + Copy,
      OP: SimdUnaryOperator<BE,T,Input=<BE as SimdReg<T>>::Reg,Output=<BE as SimdReg<T>>::Reg,ScalarOutput=T>,
      (T,T,T): SupportedOperation<Kind=Homogeneous> {
    #[inline(always)]
    unsafe fn scalar_query_matrix<'a,const N: usize,const M: usize>(&self, l: MatrixView<'a,T,N,M>, operator: &OP, acc: MatrixMutView<'a,T,N,M>) {
        let mut acc = acc;

        unsafe {
            let l_ref = l.as_ref();

            let ref_acc = acc.as_mut();

            let chunks_l = l_ref.chunks_exact(M);
            let acc_chunks = ref_acc.chunks_exact_mut(M);

            for (cl,acc_c) in chunks_l.zip(acc_chunks) {
                let chunks_cl = cl.chunks_exact(<Self as SimdLanes<T>>::LANES);
                let acc = acc_c.chunks_exact_mut(<Self as SimdLanes<T>>::LANES);

                for (cl,acc) in chunks_cl.zip(acc) {
                    let rl = self.load(cl.as_ptr());

                    let ro = operator.apply_lanes(rl);

                    self.store(acc.as_mut_ptr(),ro);
                }

                if M % <Self as SimdLanes<T>>::LANES != 0 {
                    let chunks_l_remainder = cl.chunks_exact(<Self as SimdLanes<T>>::LANES).remainder();
                    let acc_chunks_c_remainder = acc_c.chunks_exact_mut(<Self as SimdLanes<T>>::LANES).into_remainder();

                    let rl = self.partial_load(chunks_l_remainder, M % <Self as SimdLanes<T>>::LANES);

                    let rr = operator.apply_lanes(rl);

                    self.partial_store(acc_chunks_c_remainder,rr, M % <Self as SimdLanes<T>>::LANES);
                }
            }
        }
    }
}
impl<SL,SR,SO,OP,BE> SimdScalarQueryMatrix<SL,SR,SO,OP,Widen> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdLanes<SL> +
              SimdLanes<SO> +
              SimdSplat<SL> +
              SimdLoad<SL> +
              SimdPartialLoad<SL> +
              SimdStoreSeq<SO,<OP as SimdUnaryOperator<BE,SL>>::Output> +
              SimdPartialStoreSeq<SO,<OP as SimdUnaryOperator<BE,SL>>::Output>,
      SO: Default + Copy,
      SL: Mul<SR,Output=SO> + Copy,
      SR: Copy,
      OP: SimdUnaryOperator<BE,SL,Input=<BE as SimdReg<SL>>::Reg,ScalarOutput=SO>,
      <OP as SimdUnaryOperator<BE,SL>>::Output: RegsCount,
      (SL,SR,SO): SupportedOperation<Kind=Widen> {
    #[inline(always)]
    unsafe fn scalar_query_matrix<'a,const N: usize,const M: usize>(&self, l: MatrixView<'a,SL,N,M>, operator: &OP, acc: MatrixMutView<'a,SO,N,M>) {
        let mut acc = acc;

        unsafe {
            let l_ref = l.as_ref();

            let ref_acc = acc.as_mut();

            let chunks_l = l_ref.chunks_exact(M);
            let acc_chunks_r = ref_acc.chunks_exact_mut(M);

            for (cl,acc_cr) in chunks_l.zip(acc_chunks_r) {
                let chunks_cl = cl.chunks_exact(<Self as SimdLanes<SL>>::LANES);
                let acc_chunks_cr = acc_cr.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT);

                for (cl,acc_cr) in chunks_cl.zip(acc_chunks_cr) {
                    let rl = self.load(cl.as_ptr());

                    let ro = operator.apply_lanes(rl);

                    self.store_seq(acc_cr.as_mut_ptr(),ro);
                }

                if M % <Self as SimdLanes<SL>>::LANES != 0 {
                    let chunks_l_remainder = cl.chunks_exact(<Self as SimdLanes<SL>>::LANES).remainder();
                    let acc_chunks_cr_remainder = acc_cr.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT).into_remainder();

                    let rl = self.partial_load(chunks_l_remainder, M % <Self as SimdLanes<SL>>::LANES);

                    let rr = operator.apply_lanes(rl);

                    self.partial_store_seq::<M>(acc_chunks_cr_remainder,rr);
                }
            }
        }
    }
}
impl<T,OP,BE> SimdScalarQueryAssignMatrix<T,T,OP,Homogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<T> +
              SimdLanes<T> +
              SimdRows<T> +
              SimdMask<T> +
              SimdSplat<T> +
              SimdLoad<T> +
              SimdPartialLoad<T> +
              SimdStore<T> +
              SimdPartialStore<T>,
          OP: SimdUnaryOperator<BE,T,Input=<BE as SimdReg<T>>::Reg,Output=<BE as SimdReg<T>>::Reg,ScalarOutput=T>,
          T: Default + Mul<Output=T> + Copy,
          (T,T,T): SupportedOperation<Kind=Homogeneous> {
    #[inline(always)]
    unsafe fn scalar_query_assign_matrix<'a,const N: usize,const M: usize>(&self, l: MatrixMutView<'a,T,N,M>, operator: &OP) {
        unsafe {
            let mut l = l;
            let l_ref = l.as_mut();

            let chunks_l = l_ref.chunks_exact_mut(M);

            for cl in chunks_l {
                let chunks_l = cl.chunks_exact_mut(<Self as SimdLanes<T>>::LANES);

                for cl in chunks_l {
                    let rl = self.load(cl.as_ptr());

                    let ro = operator.apply_lanes(rl);

                    self.store(cl.as_mut_ptr(),ro);
                }

                if M % <Self as SimdLanes<T>>::LANES != 0 {
                    let chunks_l_remainder = cl.chunks_exact_mut(<Self as SimdLanes<T>>::LANES).into_remainder();

                    let rl = self.partial_load(chunks_l_remainder, M % <Self as SimdLanes<T>>::LANES);

                    let rr = operator.apply_lanes(rl);

                    self.partial_store(chunks_l_remainder,rr,M % <Self as SimdLanes<T>>::LANES);
                }
            }
        }
    }
}
impl<SI,SO,OP,BE> SimdUnaryQueryMatrix<SI,SO,OP,Heterogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SI> +
              SimdReg<SO> +
              SimdLanes<SI> +
              SimdLanes<SO> +
              SimdLoadSeq<SI,<OP as SimdUnaryOperator<BE,SI>>::Input> +
              SimdPartialLoadSeq<SI,<OP as SimdUnaryOperator<BE,SI>>::Input> +
              SimdStoreSeq<SO,<OP as SimdUnaryOperator<BE,SI>>::Output> +
              SimdPartialStoreSeq<SO,<OP as SimdUnaryOperator<BE,SI>>::Output>,
          SI: Assume<SO> + Copy,
          SO: Default + Copy,
          OP: SimdUnaryOperator<BE,SI,ScalarOutput = SO>,
          <OP as SimdUnaryOperator<BE,SI>>::Input: RegsCount,
          <OP as SimdUnaryOperator<BE,SI>>::Output: RegsCount,
          (SI,SO): SupportedOperation<Kind=Heterogeneous> {
    #[inline(always)]
    unsafe fn unary_query_matrix<'a, const N: usize,const M: usize>(&self, s: MatrixView<'_, SI, N, M>, acc:MatrixMutView<'a,SO,N,M>, operator:&OP) {
        unsafe {
            let ref_s = s.as_ref();
            let mut l = acc;
            let ref_acc = l.as_mut();

            let chunks_s = ref_s.chunks_exact(M);
            let chunks_acc = ref_acc.chunks_exact_mut(M);

            for (cs,cacc) in chunks_s.zip(chunks_acc) {
                let chunks_s = cs.chunks_exact(<Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT);
                let chunks_acc = cacc.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT);

                for (cs,cacc) in chunks_s.zip(chunks_acc) {
                    let ra = self.load_seq(cs.as_ptr());

                    let rr = operator.apply_lanes(ra);

                    self.store_seq(cacc.as_mut_ptr(),rr);
                }

                if M % <Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT != 0 {
                    let chunks_s_remainder = cs.chunks_exact(<Self as SimdLanes<SI>>::LANES * OP::Input::REGS_COUNT).remainder();
                    let chunks_acc_remainder = cacc.chunks_exact_mut(<Self as SimdLanes<SO>>::LANES * OP::Output::REGS_COUNT).into_remainder();

                    let ra = self.partial_load_seq::<M>(chunks_s_remainder);

                    let rr = operator.apply_lanes(ra);

                    self.partial_store_seq::<M>(chunks_acc_remainder,rr);
                }
            }
        }
    }
}
impl<SL,SR,SO,BE> SimdDotKernel<SL,SR,SO> for BE
    where Self: SimdReg<SL> + SimdReg<SR> + SimdReg<SO> + SimdAdd<SO,SO,SO> + SimdHSum<SO> +
                SimdLoad<SL> + SimdLoad<SR> +
                SimdPartialLoad<SL> + SimdPartialLoad<SR> + SimdZero<SO> +
                SimdLanes<SL> + SimdLanes<SR> + SimdLanes<SO> +
                SimdPartialDot<SL,SR,SO>,
          SL: Clone + Copy,
          SR: Clone + Copy,
          SO: From<SL> + From<SR> + Default + Mul<SO,Output=SO> + AddAssign,
          <Self as SimdPartialDot<SL,SR,SO>>::Output: Copy {
    #[inline(always)]
    unsafe fn dot<'a, 'b, const N: usize, const COLS: usize>(&self, l: &VectorView<'a, SL, N>, r: VectorView<'b, SR, N>) -> SO {
        let mut acc = [unsafe { <Self as SimdPartialDot<SL,SR,SO>>::zero_acc(self) };COLS];

        let ref_l = l.as_ref();
        let ref_r = r.as_ref();

        let l_chuncks = ref_l.chunks_exact(<Self as SimdLanes<SL>>::LANES * COLS);
        let r_chuncks = ref_r.chunks_exact(<Self as SimdLanes<SL>>::LANES * COLS);

        unsafe {
            for (lc, rc) in l_chuncks.zip(r_chuncks) {
                let lc = lc.chunks_exact(<Self as SimdLanes<SL>>::LANES);
                let rc = rc.chunks_exact(<Self as SimdLanes<SL>>::LANES);

                for ((lc, rc), acc) in lc.zip(rc).zip(acc.iter_mut()) {
                    let lr = self.load(lc.as_ptr());
                    let rr = self.load(rc.as_ptr());

                    *acc = self.partial_dot(lr, rr, *acc);
                }
            }

            if N % (<Self as SimdLanes<SL>>::LANES * COLS) != 0 {
                let lc = ref_l.chunks_exact(<Self as SimdLanes<SL>>::LANES * COLS).remainder().chunks_exact(<Self as SimdLanes<SL>>::LANES);
                let rc = ref_r.chunks_exact(<Self as SimdLanes<SL>>::LANES * COLS).remainder().chunks_exact(<Self as SimdLanes<SL>>::LANES);

                for ((lc, rc), acc) in lc.zip(rc).zip(acc.iter_mut()) {
                    let lr = self.load(lc.as_ptr());
                    let rr = self.load(rc.as_ptr());

                    *acc = self.partial_dot(lr, rr, *acc);
                }
            }

            if N % <Self as SimdLanes<SL>>::LANES != 0 {
                let lc = ref_l.chunks_exact(<Self as SimdLanes<SL>>::LANES).remainder();
                let rc = ref_r.chunks_exact(<Self as SimdLanes<SL>>::LANES).remainder();

                let lr = self.partial_load(lc, N % <Self as SimdLanes<SL>>::LANES);
                let rr = self.partial_load(rc, N % <Self as SimdLanes<SL>>::LANES);

                acc[0] = self.partial_dot(lr, rr, acc[0]);
            }

            let mut sum = SO::default();

            for acc in acc.iter() {
                sum += <Self as SimdHSum<SO>>::hsum(self, acc.fold(self));
            }

            sum
        }
    }
}
impl<SL, SR, SO,BE> SimdOuterProduct<SL,SR,SO> for BE
    where BE: Backend +
              SimdScalarMulVectorInto<SR,SL,SO>,
          SL: Copy {
    #[inline(always)]
    unsafe fn outer_product<'a, const N: usize, const M: usize>(&self, l: VectorView<'a, SL, N>,
                                                         r: VectorView<'a, SR, M>,
                                                         o: MatrixMutView<'a, SO, N, M>) {
        let mut o = o;

        unsafe {
            for (row,&l) in o.as_mut().chunks_exact_mut(M).zip(l.as_ref().iter()) {
                <Self as SimdScalarMulVectorInto<SR,SL,SO>>::scalarmul_vector_into(self,&r,l,row.try_into().unwrap());
            }
        }
    }
}
impl<SL,SR,SO,BE> SimdMatMulKernel<SL,SR,SO> for BE
    where Self: SimdPartialDot<SL,SR,SO> +
                SimdLanes<SL> + SimdRows<SL> + SimdZero<SL> + SimdReg<SL> + SimdLoad<SL> +
                SimdCols<SR> + SimdZero<SR> + SimdReg<SR> + SimdLoad<SR> +
                SimdZero<SO> + SimdHSum<SO> +
                SimdLanes<SR>,
          <Self as SimdReg<SL>>::Reg: Clone + Copy,
          <Self as SimdReg<SR>>::Reg: Clone + Copy,
          <Self as SimdReg<SO>>::Reg: Clone + Copy,
          SL: Copy,
          SR: Copy,
          SO: Default + AddAssign + Mul<SO,Output=SO> + From<SL> + From<SR> + Copy,
          <BE as SimdPartialDot<SL,SR,SO>>::Output: Copy {
    #[inline(always)]
    unsafe fn matmul<'a, const N: usize, const M: usize, const K: usize,const ROWS: usize,const COLS: usize>(
        &self, l: MatrixView<'a, SL, N, K>, r: ColumnMajorMatrix<'a, SR, K, M>, acc: MatrixMutView<'a,SO, N, M>) {

        let mut acc = acc;

        for i in (0..(N - N % ROWS)).step_by(ROWS) {
            for j in (0..(M - M % COLS)).step_by(COLS) {
                unsafe { self.matmul_tile::<N,M,K,{ ROWS }, { COLS }>(
                    &l, &r, ROWS, COLS, i, j, &mut acc
                ) };
            }
        }

        if M % ROWS != 0 {
            for j in (0..(M - M % COLS)).step_by(COLS) {
                unsafe { self.matmul_tile::<N,M,K,{ ROWS }, { COLS }>(
                    &l, &r, N % ROWS, COLS, N - N % ROWS, j,
                    &mut acc
                ) };
            }
        }

        if N % COLS != 0 {
            for i in (0..(N - N % ROWS)).step_by(ROWS) {
                unsafe { self.matmul_tile::<N,M,K,{ ROWS },{ COLS }>(
                    &l, &r, ROWS, M % COLS, i, M - M % COLS,
                    &mut acc
                ) };
            }
        }

        if N % ROWS != 0 && M % COLS != 0 {
            unsafe { self.matmul_tile::<N,M,K,{ ROWS }, { COLS }>(
                &l,&r,
                N % ROWS,
                M % COLS,
                N - N % ROWS,
                M - M % COLS,
                &mut acc
            ) };
        }
    }

    #[inline(always)]
    unsafe fn matmul_tile<'a,const N: usize,const M: usize,const K: usize,const ROWS: usize,const COLS: usize>(
        &self,
        l:&MatrixView<'a,SL,N,K>,
        r:&ColumnMajorMatrix<'a,SR,K,M>,
        rows:usize,
        cols:usize,
        i:usize,
        j:usize,
        acc:&mut MatrixMutView<'a,SO,N,M>
    ) {
        let mut acc_tile = [[unsafe { <Self as SimdPartialDot<SL,SR,SO>>::zero_acc(self) };COLS];ROWS];

        let ref_l = l.as_ref();
        let ref_r = r.as_ref();

        unsafe {
            let mut rr: [<Self as SimdReg<SL>>::Reg; ROWS] = std::mem::MaybeUninit::uninit().assume_init();
            let mut cr: [<Self as SimdReg<SR>>::Reg; COLS] = std::mem::MaybeUninit::uninit().assume_init();

            for k in (0..(K - K % <Self as SimdLanes<SL>>::LANES)).step_by(<Self as SimdLanes<SL>>::LANES) {
                for r in 0..rows {
                    rr[r] = <Self as SimdLoad<SL>>::load(self, ref_l[((i + r) * K + k)..].as_ptr());
                }

                for c in 0..cols {
                    cr[c] = <Self as SimdLoad<SR>>::load(self, ref_r[((j + c) * K + k)..].as_ptr());
                }

                for r in 0..rows {
                    for c in 0..cols {
                        acc_tile[r][c] = <Self as SimdPartialDot<SL, SR, SO>>::partial_dot(self, rr[r], cr[c], acc_tile[r][c]);
                    }
                }
            }

            for r in 0..rows {
                for c in 0..cols {
                    acc[(i + r,j + c)] = <Self as SimdHSum<SO>>::hsum(self,acc_tile[r][c].fold(self));
                }
            }

            for k in (K - K % <Self as SimdLanes<SL>>::LANES)..K {
                for row in 0..rows {
                    for c in 0..cols {
                        acc[(i + row,j + c)] += SO::from(l[i + row][k]) * SO::from(r.col(j + c)[k]);
                    }
                }
            }
        }
    }
}
impl<BE,T,S> SimdLinearCombinationKernel<T,T,S,Homogeneous> for BE
    where BE: Backend + NativeBackend +
          SimdReg<T> +
          SimdAdd<T,T,T,Lhs=<Self as SimdReg<T>>::Reg,Rhs=<Self as SimdReg<T>>::Reg,Output=<Self as SimdReg<T>>::Reg> +
          SimdSign<T,Input=<Self as SimdReg<T>>::Reg,Output=<Self as SimdReg<T>>::Reg> +
          SimdSplat<<S as Sign>::Mask> +
          SimdLoad<T> +
          SimdPartialLoad<T> +
          SimdStore<T> +
          SimdPartialStore<T> +
          SimdLanes<T>,
          T: BitsBitXor + Copy,
          S: Sign<Mask=<T as BitsBitXor>::Bits>,
          (T,T,T): SupportedOperation<Kind=Homogeneous> {
    #[inline(always)]
    unsafe fn linear_combination<'a, 'b, const N: usize>(&self,
                                                         mut acc: VectorMutView<'b,T,N>,
                                                         lines: &[(VectorView<'a, T, N>, S)]) {
        unsafe {
            let ref_o = acc.as_mut();

            for (line,sign) in lines {
                let mask = self.splat(sign.mask());
                let ref_r = line.as_ref();

                {
                    let chunks_r = ref_r.chunks_exact(<Self as SimdLanes<T>>::LANES);
                    let chunks_o = ref_o.chunks_exact_mut(<Self as SimdLanes<T>>::LANES);

                    for (co, cr) in chunks_o.zip(chunks_r) {
                        let ra = self.load(co.as_ptr());
                        let rb = self.load(cr.as_ptr());

                        let rr = self.sign(rb, mask);

                        let rr = self.add(ra,rr);

                        self.store(co.as_mut_ptr(), rr);
                    }
                }

                if N % <Self as SimdLanes<T>>::LANES != 0 {
                    let rem = N % <Self as SimdLanes<T>>::LANES;

                    let cr = ref_r.chunks_exact(<Self as SimdLanes<T>>::LANES).remainder();
                    let co = ref_o.chunks_exact_mut(<Self as SimdLanes<T>>::LANES).into_remainder();

                    let ra = self.partial_load(co,rem);
                    let rb = self.partial_load(cr,rem);

                    let rr = self.sign(rb, mask);

                    let rr = self.add(ra,rr);
                    self.partial_store(co, rr, rem);
                }
            }
        }
    }
}
impl<BE,SL,SR,S> SimdLinearCombinationKernel<SL,SR,S,Heterogeneous> for BE
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdAdd<SL,SR,SL,Rhs=Regs<<Self as SimdReg<SR>>::Reg,1>> +
              SimdSign<SR,Input=<Self as SimdReg<SR>>::Reg,Output=<Self as SimdReg<SR>>::Reg> +
              SimdSplat<<S as Sign>::Mask> +
              SimdLoadSeq<SL,<Self as SimdAdd<SL,SR,SL>>::Lhs> +
              SimdLoad<SR> +
              SimdPartialLoadSeq<SL,<Self as SimdAdd<SL,SR,SL>>::Lhs> +
              SimdPartialLoad<SR> +
              SimdStoreSeq<SL,<Self as SimdAdd<SL,SR,SL>>::Output> +
              SimdPartialStoreSeq<SL,<Self as SimdAdd<SL,SR,SL>>::Output> +
              SimdLanes<SR>,
          SR: BitsBitXor + Copy,
          SL: Copy,
          S: Sign<Mask=<SR as BitsBitXor>::Bits>,
          (SL,SR,SL): SupportedOperation<Kind=Heterogeneous> {
    #[inline(always)]
    unsafe fn linear_combination<'a, 'b, const N: usize>(&self,
                                                         mut acc: VectorMutView<'b,SL,N>,
                                                         lines: &[(VectorView<'a, SR, N>, S)],
    ) {
        unsafe {
            let ref_o = acc.as_mut();

            for (line,sign) in lines {
                let mask = self.splat(sign.mask());
                let ref_r = line.as_ref();

                {
                    let chunks_r = ref_r.chunks_exact(<Self as SimdLanes<SR>>::LANES);
                    let chunks_o = ref_o.chunks_exact_mut(<Self as SimdLanes<SR>>::LANES);

                    for (co, cr) in chunks_o.zip(chunks_r) {
                        let ra = self.load_seq(co.as_ptr());
                        let rb = self.load(cr.as_ptr());

                        let rr = Regs::new([self.sign(rb, mask)]);

                        let rr = self.add(ra,rr);

                        self.store_seq(co.as_mut_ptr(), rr);
                    }
                }

                if N % <Self as SimdLanes<SR>>::LANES != 0 {
                    let rem = N % <Self as SimdLanes<SR>>::LANES;

                    let cr = ref_r.chunks_exact(<Self as SimdLanes<SR>>::LANES).remainder();
                    let co = ref_o.chunks_exact_mut(<Self as SimdLanes<SR>>::LANES).into_remainder();

                    let ra = self.partial_load_seq::<N>(co);
                    let rb = self.partial_load(cr,rem);

                    let rr = Regs::new([self.sign(rb, mask)]);

                    let rr = self.add(ra,rr);
                    self.partial_store_seq::<N>(co, rr);
                }
            }
        }
    }
}
impl BitsBitAnd for i8 {
    type Bits = i8;

    #[inline(always)]
    fn bits_bitand(self,m:i8) -> Self {
        self & m
    }
}
impl BitsBitAnd for i16 {
    type Bits = i16;
    #[inline(always)]
    fn bits_bitand(self,m:i16) -> Self {
        self & m
    }
}
impl BitsBitAnd for i32 {
    type Bits = i32;
    #[inline(always)]
    fn bits_bitand(self,m:i32) -> Self {
        self & m
    }
}
impl BitsBitAnd for i64 {
    type Bits = i64;
    #[inline(always)]
    fn bits_bitand(self,m:i64) -> Self {
        self & m
    }
}
impl BitsBitAnd for f32 {
    type Bits = u32;

    #[inline(always)]
    fn bits_bitand(self, m: Self::Bits) -> Self {
        f32::from_bits(self.to_bits() & m)
    }
}
impl BitsBitAnd for f64 {
    type Bits = u64;
    #[inline(always)]
    fn bits_bitand(self, m: Self::Bits) -> Self {
        f64::from_bits(self.to_bits() & m)
    }
}
impl BitsBitOr for i8 {
    type Bits = i8;

    #[inline(always)]
    fn bits_bitor(self,m:i8) -> Self {
        self | m
    }
}
impl BitsBitOr for i16 {
    type Bits = i16;
    fn bits_bitor(self,m:i16) -> Self {
        self | m
    }
}
impl BitsBitOr for i32 {
    type Bits = i32;
    #[inline(always)]
    fn bits_bitor(self,m:i32) -> Self {
        self | m
    }
}
impl BitsBitOr for i64 {
    type Bits = i64;
    #[inline(always)]
    fn bits_bitor(self,m:i64) -> Self {
        self | m
    }
}
impl BitsBitOr for f32 {
    type Bits = u32;

    #[inline(always)]
    fn bits_bitor(self, m: Self::Bits) -> Self {
        f32::from_bits(self.to_bits() | m)
    }
}
impl BitsBitOr for f64 {
    type Bits = u64;
    #[inline(always)]
    fn bits_bitor(self, m: Self::Bits) -> Self {
        f64::from_bits(self.to_bits() | m)
    }
}
impl BitsBitXor for i8 {
    type Bits = i8;
    #[inline(always)]
    fn bits_bitxor(self,m:i8) -> Self {
        self ^ m
    }
}
impl BitsBitXor for i16 {
    type Bits = i16;
    #[inline(always)]
    fn bits_bitxor(self,m:i16) -> Self {
        self ^ m
    }
}
impl BitsBitXor for i32 {
    type Bits = i32;
    #[inline(always)]
    fn bits_bitxor(self,m:i32) -> Self {
        self ^ m
    }
}
impl BitsBitXor for i64 {
    type Bits = i64;
    #[inline(always)]
    fn bits_bitxor(self,m:i64) -> Self {
        self ^ m
    }
}
impl BitsBitXor for f32 {
    type Bits = u32;
    #[inline(always)]
    fn bits_bitxor(self, m: Self::Bits) -> Self {
        f32::from_bits(self.to_bits() ^ m)
    }
}
impl BitsBitXor for f64 {
    type Bits = u64;
    #[inline(always)]
    fn bits_bitxor(self, m: Self::Bits) -> Self {
        f64::from_bits(self.to_bits() ^ m)
    }
}
impl BitsBitNot for i8 {
    #[inline(always)]
    fn bits_bitnot(self) -> Self {
        !self
    }
}
impl BitsBitNot for i16 {
    #[inline(always)]
    fn bits_bitnot(self) -> Self {
        !self
    }
}
impl BitsBitNot for i32 {
    #[inline(always)]
    fn bits_bitnot(self) -> Self {
        !self
    }
}
impl BitsBitNot for i64 {
    #[inline(always)]
    fn bits_bitnot(self) -> Self {
        !self
    }
}
impl BitsBitNot for f32 {
    #[inline(always)]
    fn bits_bitnot(self) -> Self {
        f32::from_bits(!self.to_bits())
    }
}
impl BitsBitNot for f64 {
    #[inline(always)]
    fn bits_bitnot(self) -> Self {
        f64::from_bits(!self.to_bits())
    }
}
impl BitsShl for i16 {
    #[inline(always)]
    fn bits_shl(self,w:usize) -> Self {
        self << w
    }
}
impl BitsShl for i32 {
    #[inline(always)]
    fn bits_shl(self,w:usize) -> Self {
        self << w
    }
}
impl BitsShl for f32 {
    #[inline(always)]
    fn bits_shl(self,w:usize) -> Self {
        f32::from_bits(self.to_bits() << w)
    }
}
impl BitsShl for f64 {
    #[inline(always)]
    fn bits_shl(self,w:usize) -> Self {
        f64::from_bits(self.to_bits() << w)
    }
}
impl BitsShr for i16 {
    #[inline(always)]
    fn bits_shr(self,w:usize) -> Self {
        self >> w
    }
}
impl BitsShr for i32 {
    #[inline(always)]
    fn bits_shr(self,w:usize) -> Self {
        self >> w
    }
}
impl BitsShr for f32 {
    #[inline(always)]
    fn bits_shr(self,w:usize) -> Self {
        f32::from_bits(self.to_bits() >> w)
    }
}
impl BitsShr for f64 {
    #[inline(always)]
    fn bits_shr(self,w:usize) -> Self {
        f64::from_bits(self.to_bits() >> w)
    }
}
impl<T> Assume<T> for T {
    #[inline(always)]
    fn assume(self) -> T {
        self
    }
}
impl<T> Assume<T> for &T where T: Assume<T> + Copy {
    #[inline(always)]
    fn assume(self) -> T {
        *self
    }
}
impl Assume<f32> for f64 {
    #[inline(always)]
    fn assume(self) -> f32 {
        self as f32
    }
}
impl Assume<i8> for f64 {
    #[inline(always)]
    fn assume(self) -> i8 {
        self as i8
    }
}
impl Assume<i16> for f64 {
    #[inline(always)]
    fn assume(self) -> i16 {
        self as i16
    }
}
impl Assume<f64> for f32 {
    #[inline(always)]
    fn assume(self) -> f64 {
        self as f64
    }
}
impl Assume<i16> for f32 {
    #[inline(always)]
    fn assume(self) -> i16 {
        self as i16
    }
}
impl Assume<i8> for f32 {
    #[inline(always)]
    fn assume(self) -> i8 {
        self as i8
    }
}
impl Assume<f64> for i8 {
    #[inline(always)]
    fn assume(self) -> f64 {
        self as f64
    }
}
impl Assume<f32> for i8 {
    #[inline(always)]
    fn assume(self) -> f32 {
        self as f32
    }
}
impl Assume<i16> for i8 {
    #[inline(always)]
    fn assume(self) -> i16 {
        self as i16
    }
}
impl Assume<i32> for i8 {
    #[inline(always)]
    fn assume(self) -> i32 {
        self as i32
    }
}
impl Assume<f32> for i16 {
    #[inline(always)]
    fn assume(self) -> f32 {
        self as f32
    }
}
impl Assume<f64> for i16 {
    #[inline(always)]
    fn assume(self) -> f64 {
        self as f64
    }
}
impl Assume<i32> for i16 {
    #[inline(always)]
    fn assume(self) -> i32 {
        self as i32
    }
}
impl Assume<i8> for i16 {
    #[inline(always)]
    fn assume(self) -> i8 {
        self as i8
    }
}
impl Assume<f32> for i32 {
    #[inline(always)]
    fn assume(self) -> f32 {
        self as f32
    }
}
impl Assume<i16> for i32 {
    #[inline(always)]
    fn assume(self) -> i16 {
        self as i16
    }
}
impl Assume<i8> for i32 {
    #[inline(always)]
    fn assume(self) -> i8 {
        self as i8
    }
}
#[derive(Debug,Clone,Copy)]
pub struct SignInt<T> where T: Debug + Clone + Copy {
    mask: T
}
impl<T> SignInt<T> where T: Debug + Clone + Copy {
    pub fn mask(&self) -> T {
        self.mask
    }
}
impl Sign for SignInt<i64> {
    type Mask = i64;
    fn plus() -> Self {
        Self {
            mask: 0
        }
    }

    fn minus() -> Self {
        Self {
            mask: !0
        }
    }

    fn mask(&self) -> Self::Mask {
        self.mask
    }
}
impl Sign for SignInt<i32> {
    type Mask = i32;
    fn plus() -> Self {
        Self {
            mask: 0
        }
    }

    fn minus() -> Self {
        Self {
            mask: !0
        }
    }

    fn mask(&self) -> Self::Mask {
        self.mask
    }
}
impl Sign for SignInt<i16> {
    type Mask = i16;
    fn plus() -> Self {
        Self {
            mask: 0
        }
    }

    fn minus() -> Self {
        Self {
            mask: !0
        }
    }

    fn mask(&self) -> Self::Mask {
        self.mask
    }
}
impl Sign for SignInt<i8> {
    type Mask = i8;
    fn plus() -> Self {
        Self {
            mask: 0
        }
    }

    fn minus() -> Self {
        Self {
            mask: !0
        }
    }

    fn mask(&self) -> Self::Mask {
        self.mask
    }
}
#[derive(Debug,Clone,Copy)]
pub struct SignFloat<T>
    where T: BitsBitXor + Debug + Clone + Copy,
          <T as BitsBitXor>::Bits: Debug + Clone + Copy {
    mask: <T as BitsBitXor>::Bits
}
impl<T> SignFloat<T>
    where T: BitsBitXor + Debug + Clone + Copy,
          <T as BitsBitXor>::Bits: Debug + Clone + Copy {
    pub fn mask(&self) -> <T as BitsBitXor>::Bits {
        self.mask
    }
}
impl Sign for SignFloat<f64> {
    type Mask = u64;
    fn plus() -> Self {
        Self {
            mask: 0
        }
    }

    fn minus() -> Self {
        Self {
            mask: 1 << 63
        }
    }

    fn mask(&self) -> Self::Mask {
        self.mask
    }
}
impl Sign for SignFloat<f32> {
    type Mask = u32;
    fn plus() -> Self {
        Self {
            mask: 0
        }
    }

    fn minus() -> Self {
        Self {
            mask: 1 << 31
        }
    }

    fn mask(&self) -> Self::Mask {
        self.mask
    }
}
/// Operations Between Elements of the Same Type
pub enum Homogeneous {}
/// Operations Between Different Types
pub enum Heterogeneous {}
/// Operations Widen Output
pub enum Widen {}
/// Operations Narrow Output
pub enum Narrow {}
impl SupportedOperation for (i8, i8, i32) {
    type Kind = Widen;
}
impl SupportedOperation for (i16, i16, i32) {
    type Kind = Widen;
}
impl<T> SupportedOperation for (T, T, T) {
    type Kind = Homogeneous;
}
impl SupportedOperation for (i16, i8, i16) {
    type Kind = Heterogeneous;
}
impl SupportedOperation for (i32, i16, i32) {
    type Kind = Heterogeneous;
}
impl<T> SupportedOperation for (T,T) {
    type Kind = Homogeneous;
}
impl SupportedOperation for (i8,i16) {
    type Kind = Widen;
}
impl SupportedOperation for (i16,i32) {
    type Kind = Widen;
}
impl SupportedOperation for (i32,i8) {
    type Kind = Narrow;
}
impl SupportedOperation for (i32,i16) {
    type Kind = Narrow;
}
impl SupportedOperation for (i16,i8) {
    type Kind = Narrow;
}
impl SupportedOperation for (i16,f32) {
    type Kind = Heterogeneous;
}
impl SupportedOperation for (i32,f32) {
    type Kind = Heterogeneous;
}
impl SupportedOperation for (f32,i32) {
    type Kind = Heterogeneous;
}
impl SupportedOperation for (i8,f32) {
    type Kind = Heterogeneous;
}
impl SupportedOperation for (f32,i8) {
    type Kind = Heterogeneous;
}
/// Number of elements in a vector
pub enum Extent<const N: usize> {}
/// The size of each dimension of a multidimensional array
pub struct Dims<E: DimOne,D: Dim> {
    extent:PhantomData<E>,
    dim:PhantomData<D>
}
impl<const N:usize> Dim for Extent<N> {}
impl<const N:usize> DimOne for Extent<N> {}
impl<E:DimOne,D:Dim> Dim for Dims<E,D> {}
/// Implementation of a mapper that maps inputs using data loaded from the data loader and returns the results
pub struct LoaderMapper<D,SI,SO,L,F: FnMut(SI,<L as Loader<D>>::Output) -> SO>
    where D: Dim, L: Loader<D> {
    dim:PhantomData<D>,
    si:PhantomData<SI>,
    so:PhantomData<SO>,
    loader:L,
    f:F
}
impl<D,L,F,SI,SO> Mapper<D,SI,SO> for LoaderMapper<D,SI,SO,L,F>
    where D: Dim,
          L: Loader<D>,
          F: FnMut(SI,<L as Loader<D>>::Output) -> SO {
    #[inline(always)]
    fn map(&mut self, i: SI) -> SO {
        (self.f)(i,self.loader.load())
    }
}
/// A builder for generating mappers that use data sources
pub struct LoaderMappperBuilder {
}
impl LoaderMappperBuilder {
    /// Create a LoaderMappperBuilder
    pub fn new() -> LoaderMappperBuilder {
        LoaderMappperBuilder {
        }
    }

    /// Build a LoaderMapper from a loader and a mapping function
    pub fn build<D,SI,SO,L,F: FnMut(SI,<L as Loader<D>>::Output) -> SO>(self, loader:L,f:F) -> LoaderMapper<D,SI,SO,L,F>
        where D: Dim,
              L: Loader<D> {
        LoaderMapper {
            dim:PhantomData::<D>,
            si:PhantomData::<SI>,
            so:PhantomData::<SO>,
            loader:loader,
            f
        }
    }
}
/// A loader for loading Vector
pub struct VectorLoader<'a,T,const N:usize> where T: Copy + 'static {
    it:<VectorView<'a,T,N> as IntoIterator>::IntoIter
}
impl<'a,T,const N: usize> VectorLoader<'a,T,N> where T: Copy + 'static {
    /// Create a VectorLoader from a VectorView
    pub fn new(v:VectorView<'a,T,N>) -> VectorLoader<'a,T,N> {
        VectorLoader {
            it:v.into_iter()
        }
    }
}
impl<'a,T,const N: usize> Loader<Extent<N>> for VectorLoader<'a,T,N>
    where T: Copy + 'static {
    type Output = T;

    #[inline(always)]
    fn load(&mut self) -> Self::Output {
        *self.it.next().expect("Unable to read an item from the iterator.")
    }
}
/// A type that abstracts operators that perform addition
pub struct AddOperator<SL,SR,SO> {
    sl:PhantomData<SL>,
    sr:PhantomData<SR>,
    so:PhantomData<SO>
}
impl<SL,SR,SO> AddOperator<SL,SR,SO> {
    #[inline(always)]
    pub fn new() -> AddOperator<SL,SR,SO> {
        AddOperator {
            sl:PhantomData::<SL>,
            sr:PhantomData::<SR>,
            so:PhantomData::<SO>
        }
    }
}
impl<SL,SR,SO> BinaryOperator for AddOperator<SL,SR,SO>
    where SL: Copy + 'static,
          SR: Copy + 'static,
          SO: Copy + 'static {
    type Lhs = SL;
    type Rhs = SR;
    type Output = SO;
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
        where OP: BinaryOperator {
        f(self)
    }
}
impl<BE,SL,SR,SO> ToSimdBinaryOperator<BE> for AddOperator<SL,SR,SO>
    where BE: Backend + NativeBackend + Clone +
              SimdResolveBinaryOperator<AddOperator<SL,SR,SO>,SL,SR,SO>,
          SL: Copy,
          SR: Copy,
          SO: Copy,
          Self: BinaryOperator<Lhs=SL,Rhs=SR,Output=SO> {
    type NativeOperator = <BE as SimdResolveBinaryOperator<AddOperator<SL,SR,SO>,SL,SR,SO>>::NativeOperator;
    #[inline(always)]
    fn to_simd_operator(&self,backend:&BE) -> Self::NativeOperator {
        backend.resolve_operator(self)
    }
}
/// A type that abstracts operators that perform right shift.
pub struct ShrOperator<P,T> {
    parent:P,
    s:PhantomData<T>,
    pub width:usize
}
impl<P,T> ShrOperator<P,T> {
    #[inline(always)]
    pub fn new(parent:P,width:usize) -> ShrOperator<P,T> {
        ShrOperator {
            parent:parent,
            s:PhantomData::<T>,
            width:width
        }
    }
}
impl<P,T> BinaryOperator for ShrOperator<P,T>
    where P: BinaryOperator,
          T: Copy + 'static {
    type Lhs = P::Lhs;
    type Rhs = P::Rhs;
    type Output = T;
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
        where OP: BinaryOperator {
        f(self)
    }
}
impl<P,T> UnaryOperator for ShrOperator<P,T>
    where P: UnaryOperator,
          T: Copy + 'static {
    type Input = P::Input;
    type Output = T;
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
    where OP: UnaryOperator {
        f(self)
    }
}
impl<BE,P,T> ToSimdBinaryOperator<BE> for ShrOperator<P,T>
    where BE: Backend + NativeBackend +
              SimdResolvePartialBinaryOperator<P,ShrOperator<P,T>,Self::Lhs,Self::Rhs,T> +
              SimdReg<T> +
              SimdShiftWidth<T> +
              SimdShr<T> +
              Clone,
          P: BinaryOperator + ToSimdBinaryOperator<BE>,
          T: Copy + 'static {
    type NativeOperator = <BE as SimdResolvePartialBinaryOperator<P,ShrOperator<P,T>,Self::Lhs,Self::Rhs,T>>::NativeOperator;
    #[inline(always)]
    fn to_simd_operator(&self,backend:&BE) -> Self::NativeOperator {
        self.parent.to_simd_operator(backend).compose(|p| {
            backend.resolve_operator(p,self)
        })
    }
}
impl<BE,P,T> ToSimdUnaryOperator<BE> for ShrOperator<P,T>
    where BE: Backend + NativeBackend +
              SimdResolvePartialUnaryOperator<P,ShrOperator<P,T>,Self::Input,T> +
              SimdReg<T> +
              SimdShiftWidth<T> +
              SimdShr<T> +
              Clone,
          P: UnaryOperator + ToSimdUnaryOperator<BE>,
          T: Copy + 'static {
    type NativeOperator = <BE as SimdResolvePartialUnaryOperator<P,ShrOperator<P,T>,Self::Input,T>>::NativeOperator;
    #[inline(always)]
    fn to_simd_operator(&self,backend:&BE) -> Self::NativeOperator {
        self.parent.to_simd_operator(backend).compose(|p| {
            backend.resolve_operator(p,self)
        })
    }
}
/// A type that abstracts operators that perform scalar add.
pub struct ScalarAddOperator<P,T> {
    parent:P,
    pub value: T
}
impl<P,T> ScalarAddOperator<P,T> {
    #[inline(always)]
    pub fn new(parent:P,value:T) -> ScalarAddOperator<P,T> {
        ScalarAddOperator {
            parent:parent,
            value: value
        }
    }
}
impl<P,T> BinaryOperator for ScalarAddOperator<P,T>
    where P: BinaryOperator,
          T: Copy + 'static {
    type Lhs = P::Lhs;
    type Rhs = P::Rhs;
    type Output = T;
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
    where OP: BinaryOperator {
        f(self)
    }
}
impl<P,T> UnaryOperator for ScalarAddOperator<P,T>
    where P: UnaryOperator,
          T: Copy + 'static {
    type Input = P::Input;
    type Output = T;
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
    where OP: UnaryOperator {
        f(self)
    }
}
impl<BE,P,T> ToSimdBinaryOperator<BE> for ScalarAddOperator<P,T>
    where BE: Backend + NativeBackend +
              SimdResolvePartialBinaryOperator<P,ScalarAddOperator<P,T>,Self::Lhs,Self::Rhs,T> +
              SimdReg<T> +
              SimdSplat<T> +
              Clone,
          P: BinaryOperator + ToSimdBinaryOperator<BE>,
          T: Copy + 'static {
    type NativeOperator = <BE as SimdResolvePartialBinaryOperator<P,ScalarAddOperator<P,T>,Self::Lhs,Self::Rhs,T>>::NativeOperator;
    #[inline(always)]
    fn to_simd_operator(&self,backend:&BE) -> Self::NativeOperator {
        self.parent.to_simd_operator(backend).compose(|p| {
            backend.resolve_operator(p,self)
        })
    }
}
impl<BE,P,T> ToSimdUnaryOperator<BE> for ScalarAddOperator<P,T>
    where BE: Backend + NativeBackend +
              SimdResolvePartialUnaryOperator<P,ScalarAddOperator<P,T>,Self::Input,T> +
              SimdReg<T> +
              SimdSplat<T> +
              Clone,
          P: UnaryOperator + ToSimdUnaryOperator<BE>,
          T: Copy + 'static {
    type NativeOperator = <BE as SimdResolvePartialUnaryOperator<P,ScalarAddOperator<P,T>,Self::Input,T>>::NativeOperator;
    #[inline(always)]
    fn to_simd_operator(&self,backend:&BE) -> Self::NativeOperator {
        self.parent.to_simd_operator(backend).compose(|p| {
            backend.resolve_operator(p,self)
        })
    }
}
/// A type that abstracts operators that perform demotion.
pub struct DemoteOperator<P,T> {
    parent:P,
    s:PhantomData<T>,
}
impl<P,T> DemoteOperator<P,T> {
    #[inline(always)]
    pub fn new(parent:P) -> DemoteOperator<P,T> {
        DemoteOperator {
            parent:parent,
            s:PhantomData::<T>,
        }
    }
}
impl<P,T> BinaryOperator for DemoteOperator<P,T>
    where P: BinaryOperator,
          T: Copy + 'static {
    type Lhs = P::Lhs;
    type Rhs = P::Rhs;
    type Output = T;
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
        where OP: BinaryOperator {
        f(self)
    }
}
impl<P,T> UnaryOperator for DemoteOperator<P,T>
    where P: UnaryOperator,
          T: Copy + 'static {
    type Input = P::Input;
    type Output = T;
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
        where OP: UnaryOperator {
        f(self)
    }
}
impl<BE,P,T> ToSimdBinaryOperator<BE> for DemoteOperator<P,T>
    where BE: Backend + NativeBackend +
              SimdResolvePartialBinaryOperator<P,DemoteOperator<P,T>,Self::Lhs,Self::Rhs,T> +
              SimdReg<T> +
              Clone,
      P: BinaryOperator + ToSimdBinaryOperator<BE>,
      T: Copy + 'static {
    type NativeOperator = <BE as SimdResolvePartialBinaryOperator<P,DemoteOperator<P,T>,Self::Lhs,Self::Rhs,T>>::NativeOperator;
    #[inline(always)]
    fn to_simd_operator(&self,backend:&BE) -> Self::NativeOperator {
        self.parent.to_simd_operator(backend).compose(|p| {
            backend.resolve_operator(p,self)
        })
    }
}
impl<BE,P,T> ToSimdUnaryOperator<BE> for DemoteOperator<P,T>
    where BE: Backend + NativeBackend +
              SimdResolvePartialUnaryOperator<P,DemoteOperator<P,T>,Self::Input,T> +
              SimdReg<T> +
              Clone,
          P: UnaryOperator + ToSimdUnaryOperator<BE>,
          T: Copy + 'static {
    type NativeOperator = <BE as SimdResolvePartialUnaryOperator<P,DemoteOperator<P,T>,Self::Input,T>>::NativeOperator;
    #[inline(always)]
    fn to_simd_operator(&self,backend:&BE) -> Self::NativeOperator {
        self.parent.to_simd_operator(backend).compose(|p| {
            backend.resolve_operator(p,self)
        })
    }
}
/// A type that abstracts input operators.
pub struct UnaryInputOperator<T> {
    s:PhantomData<T>,
}
impl<T> UnaryInputOperator<T> {
    #[inline(always)]
    pub fn new() -> UnaryInputOperator<T> {
        UnaryInputOperator {
            s:PhantomData::<T>,
        }
    }
}
impl<T> UnaryOperator for UnaryInputOperator<T>
    where T: Copy + 'static {
    type Input = T;
    type Output = T;
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
        where OP: UnaryOperator {
        f(self)
    }
}
impl<BE,T> ToSimdUnaryOperator<BE> for UnaryInputOperator<T>
    where BE: Backend + NativeBackend +
              SimdResolveUnaryOperator<UnaryInputOperator<T>,Self::Input,T> +
              SimdReg<T> +
              Clone,
          T: Copy + 'static {
    type NativeOperator = <BE as SimdResolveUnaryOperator<UnaryInputOperator<T>,Self::Input,T>>::NativeOperator;
    #[inline(always)]
    fn to_simd_operator(&self,backend:&BE) -> Self::NativeOperator {
        backend.resolve_operator(self)
    }
}
