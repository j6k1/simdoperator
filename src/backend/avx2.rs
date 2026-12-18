//! Implementation of SIMD Operations Using AVX2

use std::arch::x86_64::{__m256, __m256d, __m256i, _mm256_add_epi16, _mm256_add_epi32, _mm256_add_epi8, _mm256_add_pd, _mm256_add_ps, _mm256_and_pd, _mm256_and_ps, _mm256_and_si256, _mm256_andnot_si256, _mm256_blendv_epi8, _mm256_blendv_pd, _mm256_blendv_ps, _mm256_castpd256_pd128, _mm256_castpd_si256, _mm256_castps256_ps128, _mm256_castps_si256, _mm256_castsi256_pd, _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cmp_pd, _mm256_cmp_ps, _mm256_cmpeq_epi16, _mm256_cmpeq_epi32, _mm256_cmpeq_epi8, _mm256_cmpgt_epi16, _mm256_cmpgt_epi32, _mm256_cmpgt_epi8, _mm256_cvtepi16_epi32, _mm256_cvtepi32_ps, _mm256_cvtepi8_epi16, _mm256_cvtps_epi32, _mm256_extractf128_pd, _mm256_extractf128_ps, _mm256_extracti128_si256, _mm256_fmadd_pd, _mm256_fmadd_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_mul_pd, _mm256_mul_ps, _mm256_mullo_epi16, _mm256_mullo_epi32, _mm256_or_si256, _mm256_packs_epi16, _mm256_packs_epi32, _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_set1_epi8, _mm256_set1_pd, _mm256_set1_ps, _mm256_setzero_pd, _mm256_setzero_ps, _mm256_setzero_si256, _mm256_sllv_epi32, _mm256_sllv_epi64, _mm256_srlv_epi32, _mm256_srlv_epi64, _mm256_storeu_pd, _mm256_storeu_ps, _mm256_storeu_si256, _mm256_sub_epi16, _mm256_sub_epi32, _mm256_sub_epi8, _mm256_sub_pd, _mm256_sub_ps, _mm256_unpackhi_epi32, _mm256_unpackhi_ps, _mm256_unpacklo_epi32, _mm256_unpacklo_ps, _mm256_xor_si256, _mm_add_epi32, _mm_add_pd, _mm_add_ps, _mm_add_sd, _mm_add_ss, _mm_cvtsd_f64, _mm_cvtsi128_si32, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps, _mm_srli_si128, _mm_unpackhi_pd, _CMP_EQ_OQ, _CMP_GT_OQ, _mm256_srav_epi32, _mm256_srav_epi64, _mm256_load_si256, _mm256_load_ps, _mm256_load_pd, _mm256_store_si256, _mm256_store_ps, _mm256_store_pd};
use std::mem;
use std::mem::MaybeUninit;
use std::ops::{Add, AddAssign, Mul};
use std::ptr::copy_nonoverlapping;
use crate::backend::common::{mm_shuffle, Backend, Regs, Extent, AddOperator, ShrOperator, DemoteOperator, ScalarAddOperator, UnaryInputOperator, Homogeneous};
use crate::traits::{SimdCols, SimdDot, SimdHSum, SimdLanes, SimdLoad, SimdMask, SimdMatMul, SimdMatVec, SimdMulAdd, SimdPartialDot, SimdReg, SimdRows, SimdStore, SimdTranspose, SimdVMat, SimdZero, SimdAdd, SimdSub, SimdMul, SimdPromote, SimdScalarMul, SimdSplat, SimdBitOr, SimdBitAnd, SimdReinterpret, SimdBitXor, SimdBitNot, BitsBitAnd, BitsBitOr, BitsBitXor, SimdShl, SimdShr, SimdDemote, SimdConvert, FoldRegs, SimdShiftWidth, NativeBackend, SimdDotKernel, SimdMatMulKernel, SimdAddVector, SimdQueryVector, SimdMapVMat, Mapper, SimdResolveBinaryOperator, ToSimdBinaryOperator, SimdResolvePartialBinaryOperator, SimdBinaryOperator, SimdCombinationQueryVector, SimdLoadAligned, SimdStoreAligned, SimdRegBuf, SimdLinearCombination, SimdLinearCombinationKernel, SimdAddAssignVector, SimdQueryAssignVector, SimdUnaryCombinationQueryVector, SimdUnaryOperator, SimdResolveUnaryOperator, SimdResolvePartialUnaryOperator, ToSimdUnaryOperator, BinaryOperator, UnaryOperator, SupportedOperation, SimdSubVector, SimdMulVector, SimdScalarMulVector, SimdScalarQueryVector, SimdScalarMulAssignVector, SimdScalarQueryAssignVector, SimdMulAssignVector, SimdScalarQueryVectorInto, SimdScalarMulVectorInto, SimdScalarMulAssignMatrix, SimdScalarQueryAssignMatrix, SimdScalarMulMatrix, SimdScalarQueryMatrix, SimdSubAssignVector, SimdBitOrVector, SimdBitAndVector, SimdBitOpQueryVector, SimdBitXorVector, SimdBitNotVector, BitsBitNot, SimdShlVector, BitsShl, SimdShrVector, BitsShr, SimdScalarBitOrVector, SimdUnaryQueryVector, SimdScalarBitAndVector, SimdScalarBitXorVector, SimdAddAssignMatrix, SimdQueryAssignMatrix, SimdPromoteVector, SimdDemoteVector, Assume, SimdConvertVector, SimdConvertMatrix, SimdUnaryQueryMatrix};
use crate::{ColumnMajorMatrix, MatrixMutView, MatrixView, OwnedVector, VectorMutView, VectorView};
use crate::backend::common::operator::query::{SimdQueryAddOperator, SimdQueryDemoteOperator, SimdQueryScalarAddOperator, SimdQueryShrOperator, SimdQueryUnaryInputOperator};
use crate::backend::common::operator::{SimdAddOperator, SimdBitAndOperator, SimdBitOrOperator, SimdBitXorOperator, SimdScalarBitAndOperator, SimdBitNotOperator, SimdScalarBitOrOperator, SimdScalarBitXorOperator, SimdMulOperator, SimdScalarMulOperator, SimdShlOperator, SimdShrOperator, SimdSubOperator, SimdPromoteOperator, SimdDemoteOperator, SimdConvertOperator};
use crate::error::InstantiationError;
use crate::traits::kernel::{SimdCombinationQueryVectorKernel, SimdUnaryCombinationQueryVectorKernel};

/// Avx2 Backend
#[derive(Clone)]
pub struct Avx2 {

}
impl Backend for Avx2 {
    #[inline(always)]
    fn new() -> Result<Self,InstantiationError> {
        Ok(Avx2 {})
    }
}
impl NativeBackend for Avx2 {}
impl SimdLanes<f32> for Avx2 {
    const LANES: usize = 8;
}
impl SimdLanes<f64> for Avx2 {
    const LANES: usize = 4;
}
impl SimdLanes<i8> for Avx2 {
    const LANES: usize = 32;
}
impl SimdLanes<i16> for Avx2 {
    const LANES: usize = 16;
}
impl SimdLanes<i32> for Avx2 {
    const LANES: usize = 8;
}
impl SimdLanes<i64> for Avx2 {
    const LANES: usize = 4;
}
impl SimdRows<i8> for Avx2 {
    const ROWS: usize = 1;
}
impl SimdRows<i16> for Avx2 {
    const ROWS: usize = 1;
}
impl SimdRows<i32> for Avx2 {
    const ROWS: usize = 2;
}
impl SimdRows<i64> for Avx2 {
    const ROWS: usize = 1;
}
impl SimdRows<f32> for Avx2 {
    const ROWS: usize = 2;
}
impl SimdRows<f64> for Avx2 {
    const ROWS: usize = 1;
}
impl SimdCols<i8> for Avx2 {
    const COLS: usize = 4;
}
impl SimdCols<i16> for Avx2 {
    const COLS: usize = 2;
}
impl SimdCols<i32> for Avx2 {
    const COLS: usize = 2;
}
impl SimdCols<f32> for Avx2 {
    const COLS: usize = 2;
}
impl SimdCols<f64> for Avx2 {
    const COLS: usize = 1;
}
impl SimdReg<i8> for Avx2 {
    type Reg = __m256i;
    type Mask = __m256i;
    type Bits = i8;
    type ShiftWidth = __m256i;
}
impl SimdReg<i16> for Avx2 {
    type Reg = __m256i;
    type Mask = __m256i;
    type Bits = i16;
    type ShiftWidth = __m256i;
}
impl SimdReg<i32> for Avx2 {
    type Reg = __m256i;
    type Mask = __m256i;
    type Bits = i32;
    type ShiftWidth = __m256i;
}
impl SimdReg<i64> for Avx2 {
    type Reg = __m256i;
    type Mask = __m256i;
    type Bits = i64;
    type ShiftWidth = __m256i;
}
impl SimdReg<u32> for Avx2 {
    type Reg = __m256i;
    type Mask = __m256i;
    type Bits = u32;
    type ShiftWidth = __m256i;
}
impl SimdReg<u64> for Avx2 {
    type Reg = __m256i;
    type Mask = __m256i;
    type Bits = u64;
    type ShiftWidth = __m256i;
}
impl SimdReg<f32> for Avx2 {
    type Reg = __m256;
    type Mask = __m256i;
    type Bits = i32;
    type ShiftWidth = __m256i;
}
impl SimdReg<f64> for Avx2 {
    type Reg = __m256d;
    type Mask = __m256i;
    type Bits = i64;
    type ShiftWidth = __m256i;
}
impl FoldRegs<i32,Avx2> for __m256i
    where Avx2: SimdReg<i32,Reg=__m256i> + SimdReg<i8,Reg=__m256i> + SimdReg<i16,Reg=__m256i> {
    fn fold(&self, _: &Avx2) -> __m256i {
        *self
    }
}
impl FoldRegs<f32,Avx2> for __m256 where Avx2: SimdReg<f32,Reg=__m256> {
    fn fold(&self, _: &Avx2) -> __m256 {
        *self
    }
}
impl FoldRegs<f64,Avx2> for __m256d where Avx2: SimdReg<f64,Reg=__m256d> {
    fn fold(&self, _: &Avx2) -> __m256d {
        *self
    }
}
const BS: usize = 32;
#[repr(align(32))]
pub struct AlignedAvx2Buffer([MaybeUninit<u8>; BS]);
impl AsRef<[MaybeUninit<u8>]> for AlignedAvx2Buffer {
    fn as_ref(&self) -> &[MaybeUninit<u8>] {
        &self.0
    }
}
impl AsMut<[MaybeUninit<u8>]> for AlignedAvx2Buffer {
    fn as_mut(&mut self) -> &mut [MaybeUninit<u8>] {
        &mut self.0
    }
}
impl SimdRegBuf for Avx2 {
    type Buffer = AlignedAvx2Buffer;

    unsafe fn uninit() -> Self::Buffer {
        let buf: [MaybeUninit<u8>; BS] = unsafe { MaybeUninit::<[MaybeUninit<u8>; BS]>::uninit().assume_init() };

        AlignedAvx2Buffer(buf)
    }

    unsafe fn initialized<T>(input: &[T], rem: usize) -> Self::Buffer {
        let mut buf: [MaybeUninit<u8>; BS] = unsafe { MaybeUninit::<[MaybeUninit<u8>; BS]>::uninit().assume_init() };

        let ptr = buf.as_mut_ptr() as *mut u8;

        unsafe {
            copy_nonoverlapping(input.as_ptr(), buf.as_mut_ptr() as *mut u8 as *mut T, rem);
            std::ptr::write_bytes(ptr.add(rem * mem::size_of::<T>()), 0, BS - rem * mem::size_of::<T>());
        }

        AlignedAvx2Buffer(buf)
    }
}
impl SimdLoad<i8> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load(&self, ptr: *const i8) -> Self::Reg {
        unsafe {
            _mm256_loadu_si256(ptr as *const __m256i)
        }
    }
}
impl SimdLoad<i16> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load(&self, ptr: *const i16) -> Self::Reg {
        unsafe {
            _mm256_loadu_si256(ptr as *const __m256i)
        }
    }
}
impl SimdLoad<i32> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load(&self, ptr: *const i32) -> Self::Reg {
        unsafe {
            _mm256_loadu_si256(ptr as *const __m256i)
        }
    }
}
impl SimdLoad<i64> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load(&self, ptr: *const i64) -> Self::Reg {
        unsafe {
            _mm256_loadu_si256(ptr as *const __m256i)
        }
    }
}
impl SimdLoad<u32> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load(&self, ptr: *const u32) -> Self::Reg {
        unsafe {
            _mm256_loadu_si256(ptr as *const __m256i)
        }
    }
}
impl SimdLoad<u64> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load(&self, ptr: *const u64) -> Self::Reg {
        unsafe {
            _mm256_loadu_si256(ptr as *const __m256i)
        }
    }
}
impl SimdLoad<f32> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load(&self, ptr: *const f32) -> Self::Reg {
        unsafe {
            _mm256_loadu_ps(ptr)
        }
    }
}
impl SimdLoad<f64> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load(&self, ptr: *const f64) -> Self::Reg {
        unsafe {
            _mm256_loadu_pd(ptr)
        }
    }
}
impl SimdLoadAligned<i8> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load_aligned(&self, ptr: *const i8) -> Self::Reg {
        unsafe {
            _mm256_load_si256(ptr as *const __m256i)
        }
    }
}
impl SimdLoadAligned<i16> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load_aligned(&self, ptr: *const i16) -> Self::Reg {
        unsafe {
            _mm256_load_si256(ptr as *const __m256i)
        }
    }
}
impl SimdLoadAligned<i32> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load_aligned(&self, ptr: *const i32) -> Self::Reg {
        unsafe {
            _mm256_load_si256(ptr as *const __m256i)
        }
    }
}
impl SimdLoadAligned<i64> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load_aligned(&self, ptr: *const i64) -> Self::Reg {
        unsafe {
            _mm256_load_si256(ptr as *const __m256i)
        }
    }
}
impl SimdLoadAligned<u32> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load_aligned(&self, ptr: *const u32) -> Self::Reg {
        unsafe {
            _mm256_load_si256(ptr as *const __m256i)
        }
    }
}
impl SimdLoadAligned<u64> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load_aligned(&self, ptr: *const u64) -> Self::Reg {
        unsafe {
            _mm256_load_si256(ptr as *const __m256i)
        }
    }
}
impl SimdLoadAligned<f32> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load_aligned(&self, ptr: *const f32) -> Self::Reg {
        unsafe {
            _mm256_load_ps(ptr)
        }
    }
}
impl SimdLoadAligned<f64> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn load_aligned(&self, ptr: *const f64) -> Self::Reg {
        unsafe {
            _mm256_load_pd(ptr)
        }
    }
}
impl SimdStore<i8> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn store(&self, ptr: *mut i8, a: Self::Reg) {
        unsafe {
            _mm256_storeu_si256(ptr as *mut __m256i, a);
        }
    }
}
impl SimdStore<i16> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn store(&self, ptr: *mut i16, a: Self::Reg) {
        unsafe {
            _mm256_storeu_si256(ptr as *mut __m256i, a);
        }
    }
}
impl SimdStore<i32> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn store(&self, ptr: *mut i32, a: Self::Reg) {
        unsafe {
            _mm256_storeu_si256(ptr as *mut __m256i, a);
        }
    }
}
impl SimdStore<f32> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn store(&self, ptr: *mut f32, a: Self::Reg) {
        unsafe {
            _mm256_storeu_ps(ptr, a);
        }
    }
}
impl SimdStore<f64> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn store(&self, ptr: *mut f64, a: Self::Reg) {
        unsafe {
            _mm256_storeu_pd(ptr, a);
        }
    }
}
impl SimdStoreAligned<i8> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn store_aligned(&self, ptr: *mut i8, a: Self::Reg) {
        unsafe {
            _mm256_store_si256(ptr as *mut __m256i, a);
        }
    }
}
impl SimdStoreAligned<i16> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn store_aligned(&self, ptr: *mut i16, a: Self::Reg) {
        unsafe {
            _mm256_store_si256(ptr as *mut __m256i, a);
        }
    }
}
impl SimdStoreAligned<i32> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn store_aligned(&self, ptr: *mut i32, a: Self::Reg) {
        unsafe {
            _mm256_store_si256(ptr as *mut __m256i, a);
        }
    }
}
impl SimdStoreAligned<f32> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn store_aligned(&self, ptr: *mut f32, a: Self::Reg) {
        unsafe {
            _mm256_store_ps(ptr, a);
        }
    }
}
impl SimdStoreAligned<f64> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn store_aligned(&self, ptr: *mut f64, a: Self::Reg) {
        unsafe {
            _mm256_store_pd(ptr, a);
        }
    }
}
impl SimdMask<i8> for Avx2 where Self: SimdReg<i8> {
    #[target_feature(enable = "avx2")]
    unsafe fn cmp_gt(&self, a:Self::Reg,b:Self::Reg) -> Self::Mask {
         _mm256_cmpgt_epi8(a,b) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn cmp_eq(&self, a:Self::Reg,b:Self::Reg) -> Self::Mask {
         _mm256_cmpeq_epi8(a,b) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn select(&self, mask: Self::Mask, a: Self::Reg, b: Self::Reg) -> Self::Reg {
         _mm256_blendv_epi8(b,a,mask) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn mask_zero(&self, mask: Self::Mask, a: Self::Reg) -> Self::Reg {
         _mm256_and_si256(a, mask) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn tail_mask(&self, index: usize, total: usize) -> Self::Mask {
        let mut arr = [0u32; 8];

        for i in 0..8 {
            if index + i < total {
                arr[i] = u32::MAX;
            }
        }

        unsafe { _mm256_loadu_si256(arr.as_ptr() as *const __m256i) }
    }
}
impl SimdMask<i16> for Avx2 where Self: SimdReg<i16> {
    #[target_feature(enable = "avx2")]
    unsafe fn cmp_gt(&self, a:Self::Reg,b:Self::Reg) -> Self::Mask {
         _mm256_cmpgt_epi16(a,b) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn cmp_eq(&self, a:Self::Reg,b:Self::Reg) -> Self::Mask {
         _mm256_cmpeq_epi16(a,b) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn select(&self, mask: Self::Mask, a: Self::Reg, b: Self::Reg) -> Self::Reg {
         _mm256_blendv_epi8(b,a,mask) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn mask_zero(&self, mask: Self::Mask, a: Self::Reg) -> Self::Reg {
         _mm256_and_si256(a, mask) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn tail_mask(&self, index: usize, total: usize) -> Self::Mask {
        let mut arr = [0u32; 8];

        for i in 0..8 {
            if index + i < total {
                arr[i] = u32::MAX;
            }
        }

        unsafe { _mm256_loadu_si256(arr.as_ptr() as *const __m256i) }
    }
}
impl SimdMask<i32> for Avx2 where Self: SimdReg<i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn cmp_gt(&self, a:Self::Reg,b:Self::Reg) -> Self::Mask {
         _mm256_cmpgt_epi32(a,b) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn cmp_eq(&self, a:Self::Reg,b:Self::Reg) -> Self::Mask {
         _mm256_cmpeq_epi32(a,b) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn select(&self, mask: Self::Mask, a: Self::Reg, b: Self::Reg) -> Self::Reg {
         _mm256_blendv_epi8(b,a,mask) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn mask_zero(&self, mask: Self::Mask, a: Self::Reg) -> Self::Reg {
         _mm256_and_si256(a, mask) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn tail_mask(&self, index: usize, total: usize) -> Self::Mask {
        let mut arr = [0u32; 8];

        for i in 0..8 {
            if index + i < total {
                arr[i] = u32::MAX;
            }
        }

        unsafe { _mm256_loadu_si256(arr.as_ptr() as *const __m256i) }
    }
}
impl SimdMask<f32> for Avx2 where Self: SimdReg<f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn cmp_gt(&self, a:Self::Reg,b:Self::Reg) -> Self::Mask {
         _mm256_castps_si256(_mm256_cmp_ps(a,b, _CMP_GT_OQ)) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn cmp_eq(&self, a:Self::Reg,b:Self::Reg) -> Self::Mask {
         _mm256_castps_si256(_mm256_cmp_ps(a,b, _CMP_EQ_OQ)) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn select(&self, mask: Self::Mask, a: Self::Reg, b: Self::Reg) -> Self::Reg {
         _mm256_blendv_ps(b, a, _mm256_castsi256_ps(mask)) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn mask_zero(&self, mask: Self::Mask, a: Self::Reg) -> Self::Reg {
         _mm256_and_ps(a,_mm256_castsi256_ps(mask)) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn tail_mask(&self, index: usize, total: usize) -> Self::Mask {
        let mut arr = [0u32; 8];

        for i in 0..8 {
            if index + i < total {
                arr[i] = u32::MAX;
            }
        }

        unsafe { _mm256_loadu_si256(arr.as_ptr() as *const __m256i) }
    }
}
impl SimdMask<f64> for Avx2 where Self: SimdReg<f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn cmp_gt(&self, a:Self::Reg,b:Self::Reg) -> Self::Mask {
         _mm256_castpd_si256(_mm256_cmp_pd(a,b, _CMP_GT_OQ)) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn cmp_eq(&self, a:Self::Reg,b:Self::Reg) -> Self::Mask {
         _mm256_castpd_si256(_mm256_cmp_pd(a,b, _CMP_EQ_OQ)) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn select(&self, mask: Self::Mask, a: Self::Reg, b: Self::Reg) -> Self::Reg {
         _mm256_blendv_pd(b, a, _mm256_castsi256_pd(mask)) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn mask_zero(&self, mask: Self::Mask, a: Self::Reg) -> Self::Reg {
         _mm256_and_pd(a,_mm256_castsi256_pd(mask)) 
    }

    #[target_feature(enable = "avx2")]
    unsafe fn tail_mask(&self, index: usize, total: usize) -> Self::Mask {
        let mut arr = [0u32; 8];

        for i in 0..8 {
            if index + i < total {
                arr[i] = u32::MAX;
            }
        }

        unsafe { _mm256_loadu_si256(arr.as_ptr() as *const __m256i) }
    }
}
impl SimdPromote<i8,i16> for Avx2 where Self: SimdReg<i8> + SimdReg<i16> {
    type Output = Regs<<Self as SimdReg<i16>>::Reg,2>;

    #[target_feature(enable = "avx2")]
    unsafe fn promotion(&self, reg: <Self as SimdReg<i8>>::Reg) -> <Self as SimdPromote<i8,i16>>::Output {
        let lo = _mm256_castsi256_si128(reg);
        let hi = _mm256_extracti128_si256(reg,1);

        Regs::new([_mm256_cvtepi8_epi16(lo),_mm256_cvtepi8_epi16(hi)])
    }
}
impl SimdPromote<i16,i32> for Avx2 where Self: SimdReg<i16> + SimdReg<i32> {
    type Output = Regs<<Self as SimdReg<i32>>::Reg,2>;

    #[target_feature(enable = "avx2")]
    unsafe fn promotion(&self, reg: <Self as SimdReg<i16>>::Reg) -> <Self as SimdPromote<i16,i32>>::Output {
        let lo = _mm256_castsi256_si128(reg);
        let hi = _mm256_extracti128_si256(reg,1);

        let lo32 = _mm256_cvtepi16_epi32(lo);
        let hi32 = _mm256_cvtepi16_epi32(hi);

        Regs::new([lo32,hi32])
    }
}
impl SimdPromote<i8,i32> for Avx2
    where Self: SimdReg<i8> +
                SimdReg<i16> +
                SimdReg<i32> +
                SimdPromote<i8,i16> +
                SimdPromote<i16,i32> {
    type Output = Regs<<Self as SimdReg<i32>>::Reg,4>;

    #[target_feature(enable = "avx2")]
    unsafe fn promotion(&self, reg: <Self as SimdReg<i8>>::Reg) -> <Self as SimdPromote<i8,i32>>::Output {
        let regs = unsafe { <Self as SimdPromote<i8,i16>>::promotion(self, reg) };

        let &[lo,hi] = regs.as_ref();

        let lo32 = unsafe { <Self as SimdPromote<i16,i32>>::promotion(self, lo) };
        let hi32 = unsafe { <Self as SimdPromote<i16,i32>>::promotion(self, hi) };

        let &[lo_lo,lo_hi] = lo32.as_ref();
        let &[hi_lo,hi_hi] = hi32.as_ref();

        Regs::new([lo_lo,lo_hi,hi_lo,hi_hi])
    }
}
impl SimdDemote<i32,i16> for Avx2 where Self: SimdReg<i32> + SimdReg<i16> {
    type Input = Regs<<Self as SimdReg<i32>>::Reg,2>;

    #[target_feature(enable = "avx2")]
    unsafe fn demotion(&self, reg: Regs<<Self as SimdReg<i32>>::Reg,2>) -> <Self as SimdReg<i16>>::Reg {
        let &[lo32,hi32] = reg.as_ref();

        _mm256_permute4x64_epi64(_mm256_packs_epi32(lo32, hi32),mm_shuffle(3,1,2,0))
    }
}
impl SimdDemote<i16,i8> for Avx2 where Self: SimdReg<i16> + SimdReg<i8> {
    type Input = Regs<<Self as SimdReg<i16>>::Reg,2>;
    #[target_feature(enable = "avx2")]
    unsafe fn demotion(&self, reg: Regs<<Self as SimdReg<i16>>::Reg,2>) -> <Self as SimdReg<i8>>::Reg {
        let &[lo_16,hi_16] = reg.as_ref();

        _mm256_permute4x64_epi64(_mm256_packs_epi16(lo_16, hi_16),mm_shuffle(3,1,2,0))
    }
}
impl SimdDemote<i32,i8> for Avx2
    where Self: SimdReg<i32> +
                SimdReg<i16> +
                SimdReg<i8> +
                SimdDemote<i32,i16> +
                SimdDemote<i16,i8> {
    type Input = Regs<<Self as SimdReg<i32>>::Reg,4>;

    #[target_feature(enable = "avx2")]
    unsafe fn demotion(&self, reg: Regs<<Self as SimdReg<i32>>::Reg,4>) -> <Self as SimdReg<i8>>::Reg {
        let &[lo_lo,lo_hi,hi_lo,hi_hi] = reg.as_ref();

        let lo = Regs::new([lo_lo,lo_hi]);
        let hi = Regs::new([hi_lo,hi_hi]);

        let lo_16 = unsafe { <Self as SimdDemote<i32,i16>>::demotion(self,lo) };
        let hi_16 = unsafe { <Self as SimdDemote<i32,i16>>::demotion(self,hi) };

        unsafe { <Self as SimdDemote<i16,i8>>::demotion(self,Regs::new([lo_16,hi_16])) }
    }
}
impl SimdConvert<i16,f32> for Avx2 where Self: SimdReg<i16> + SimdReg<f32> {
    type Input = Regs<<Self as SimdReg<i16>>::Reg,1>;
    type Output = Regs<<Self as SimdReg<f32>>::Reg,2>;

    #[target_feature(enable = "avx2")]
    unsafe fn convert(&self, reg: Regs<<Self as SimdReg<i16>>::Reg,1>) -> <Self as SimdConvert<i16,f32>>::Output {
        let &[reg] = reg.as_ref();

        let lo_i16 = _mm256_castsi256_si128(reg);
        let hi_i16 = _mm256_extracti128_si256(reg, 1);

        let lo_i32 = _mm256_cvtepi16_epi32(lo_i16);
        let hi_i32 = _mm256_cvtepi16_epi32(hi_i16);

        let lo_f32 = _mm256_cvtepi32_ps(lo_i32);
        let hi_f32 = _mm256_cvtepi32_ps(hi_i32);

        Regs::new([lo_f32,hi_f32])
    }
}
impl SimdConvert<i32,f32> for Avx2 where Self: SimdReg<i32> + SimdReg<f32> {
    type Input = Regs<<Self as SimdReg<i32>>::Reg,1>;
    type Output = Regs<<Self as SimdReg<f32>>::Reg,1>;

    #[target_feature(enable = "avx2")]
    unsafe fn convert(&self, reg: Regs<<Self as SimdReg<i32>>::Reg,1>) -> <Self as SimdConvert<i32,f32>>::Output {
        let &[reg] = reg.as_ref();

        Regs::new([_mm256_cvtepi32_ps(reg)])
    }
}
impl SimdConvert<f32,i32> for Avx2 where Self: SimdReg<i32> + SimdReg<f32> {
    type Input = Regs<<Self as SimdReg<f32>>::Reg,1>;
    type Output = Regs<<Self as SimdReg<i32>>::Reg,1>;

    #[target_feature(enable = "avx2")]
    unsafe fn convert(&self, reg: Regs<<Self as SimdReg<f32>>::Reg,1>) -> <Self as SimdConvert<f32,i32>>::Output {
        let &[reg] = reg.as_ref();

        Regs::new([_mm256_cvtps_epi32(reg)])
    }
}
impl SimdConvert<i8,f32> for Avx2
    where Self: SimdReg<i8> +
                SimdReg<i16> +
                SimdReg<i32> +
                SimdReg<f32> +
                SimdPromote<i8,i16> +
                SimdPromote<i16,i32> +
                SimdConvert<i32,f32> {
    type Input = Regs<<Self as SimdReg<i8>>::Reg,1>;
    type Output = Regs<<Self as SimdReg<f32>>::Reg,4>;

    #[target_feature(enable = "avx2")]
    unsafe fn convert(&self, reg: Regs<<Self as SimdReg<i8>>::Reg,1>) -> <Self as SimdConvert<i8,f32>>::Output {
        let &[reg] = reg.as_ref();

        let &[lo16,hi16] = unsafe { <Self as SimdPromote<i8,i16>>::promotion(self,reg) }.as_ref();

        let &[lo_lo_i32,lo_hi_i32] = unsafe { <Self as SimdPromote<i16,i32>>::promotion(self,lo16) }.as_ref();
        let &[hi_lo_i32,hi_hi_i32] = unsafe { <Self as SimdPromote<i16,i32>>::promotion(self,hi16) }.as_ref();

        Regs::new([
            unsafe { <Self as SimdConvert<i32,f32>>::convert(self,Regs::new([lo_lo_i32])) }.as_ref()[0],
            unsafe { <Self as SimdConvert<i32,f32>>::convert(self,Regs::new([lo_hi_i32])) }.as_ref()[0],
            unsafe { <Self as SimdConvert<i32,f32>>::convert(self,Regs::new([hi_lo_i32])) }.as_ref()[0],
            unsafe { <Self as SimdConvert<i32,f32>>::convert(self,Regs::new([hi_hi_i32])) }.as_ref()[0],
        ])
    }
}
impl SimdConvert<f32,i8> for Avx2
    where Self: SimdReg<i8> +
                SimdReg<i16> +
                SimdReg<i32> +
                SimdReg<f32> +
                SimdPromote<i8,i16> +
                SimdPromote<i16,i32> +
                SimdConvert<f32,i32> {
    type Input = Regs<<Self as SimdReg<f32>>::Reg,4>;
    type Output = Regs<<Self as SimdReg<i8>>::Reg,1>;

    #[target_feature(enable = "avx2")]
    unsafe fn convert(&self, reg: Regs<<Self as SimdReg<f32>>::Reg,4>) -> <Self as SimdConvert<f32,i8>>::Output {
        let &[lo_lo_f32,lo_hi_f32,hi_lo_f32,hi_hi_f32] = reg.as_ref();

        let &[lo_lo_i32] = unsafe { <Self as SimdConvert<f32,i32>>::convert(self,Regs::new([lo_lo_f32])) }.as_ref();
        let &[lo_hi_i32] = unsafe { <Self as SimdConvert<f32,i32>>::convert(self,Regs::new([lo_hi_f32])) }.as_ref();
        let &[hi_lo_i32] = unsafe { <Self as SimdConvert<f32,i32>>::convert(self,Regs::new([hi_lo_f32])) }.as_ref();
        let &[hi_hi_i32] = unsafe { <Self as SimdConvert<f32,i32>>::convert(self,Regs::new([hi_hi_f32])) }.as_ref();

        let lo_i16 = unsafe { <Self as SimdDemote<i32,i16>>::demotion(self,Regs::new([lo_lo_i32,lo_hi_i32])) };
        let hi_i16 = unsafe { <Self as SimdDemote<i32,i16>>::demotion(self,Regs::new([hi_lo_i32,hi_hi_i32])) };

        Regs::new([unsafe { <Self as SimdDemote<i16,i8>>::demotion(self,Regs::new([lo_i16,hi_i16])) }])
    }
}
impl SimdAdd<i8,i8,i8> for Avx2 where Self: SimdReg<i8> {
    type Lhs = <Self as SimdReg<i8>>::Reg;
    type Rhs = <Self as SimdReg<i8>>::Reg;
    type Output = <Self as SimdReg<i8>>::Reg;

    #[target_feature(enable = "avx2")]
    unsafe fn add(&self, l: <Self as SimdReg<i8>>::Reg, r: <Self as SimdReg<i8>>::Reg) -> <Self as SimdReg<i8>>::Reg {
        _mm256_add_epi8(l, r)
    }
}
impl SimdAdd<i16,i16,i16> for Avx2 where Self: SimdReg<i16> {
    type Lhs = <Self as SimdReg<i16>>::Reg;
    type Rhs = <Self as SimdReg<i16>>::Reg;
    type Output = <Self as SimdReg<i16>>::Reg;
    #[target_feature(enable = "avx2")]
    unsafe fn add(&self, l: <Self as SimdReg<i16>>::Reg, r: <Self as SimdReg<i16>>::Reg) -> <Self as SimdReg<i16>>::Reg {
        _mm256_add_epi16(l, r)
    }
}
impl SimdAdd<i32,i32,i32> for Avx2 where Self: SimdReg<i32> {
    type Lhs = <Self as SimdReg<i32>>::Reg;
    type Rhs = <Self as SimdReg<i32>>::Reg;
    type Output = <Self as SimdReg<i32>>::Reg;

    #[target_feature(enable = "avx2")]
    unsafe fn add(&self, l: <Self as SimdReg<i32>>::Reg, r: <Self as SimdReg<i32>>::Reg) -> <Self as SimdReg<i32>>::Reg {
        _mm256_add_epi32(l, r)
    }
}
impl SimdAdd<f32,f32,f32> for Avx2 where Self: SimdReg<f32> {
    type Lhs = <Self as SimdReg<f32>>::Reg;
    type Rhs = <Self as SimdReg<f32>>::Reg;
    type Output = <Self as SimdReg<f32>>::Reg;

    #[target_feature(enable = "avx2")]
    unsafe fn add(&self, l: <Self as SimdReg<f32>>::Reg, r: <Self as SimdReg<f32>>::Reg) -> <Self as SimdReg<f32>>::Reg {
        _mm256_add_ps(l, r)
    }
}
impl SimdAdd<f64,f64,f64> for Avx2 where Self: SimdReg<f64> {
    type Lhs = <Self as SimdReg<f64>>::Reg;
    type Rhs = <Self as SimdReg<f64>>::Reg;
    type Output = <Self as SimdReg<f64>>::Reg;

    #[target_feature(enable = "avx2")]
    unsafe fn add(&self, l: <Self as SimdReg<f64>>::Reg, r: <Self as SimdReg<f64>>::Reg) -> <Self as SimdReg<f64>>::Reg {
        _mm256_add_pd(l, r)
    }
}
impl SimdAdd<i16,i8,i16> for Avx2
    where Self: SimdReg<i8> +
                SimdReg<i16> +
                SimdAdd<i16,i16,i16> +
                SimdPromote<i8,i16> {
    type Lhs = Regs<<Self as SimdReg<i16>>::Reg,2>;
    type Rhs = Regs<<Self as SimdReg<i8>>::Reg,1>;
    type Output = Regs<<Self as SimdReg<i16>>::Reg,2>;

    #[target_feature(enable = "avx2")]
    unsafe fn add(&self, l: Regs<<Self as SimdReg<i16>>::Reg,2>, r: Regs<<Self as SimdReg<i8>>::Reg,1>)
        -> Regs<<Self as SimdReg<i16>>::Reg,2> {
        let &[la,lb] = l.as_ref();

        let &[r] = r.as_ref();
        let &[ra,rb] = unsafe { <Self as SimdPromote<i8,i16>>::promotion(self,r) }.as_ref();

        unsafe {
            Regs::new([
                <Self as SimdAdd<i16,i16,i16>>::add(self,la,ra),
                <Self as SimdAdd<i16,i16,i16>>::add(self,lb,rb)
            ])
        }
    }
}
impl SimdAdd<i32,i16,i32> for Avx2
    where Self: SimdReg<i16> +
                SimdReg<i32> +
                SimdAdd<i32,i32,i32> +
                SimdPromote<i16,i32> {
    type Lhs = Regs<<Self as SimdReg<i32>>::Reg,2>;
    type Rhs = Regs<<Self as SimdReg<i16>>::Reg,1>;
    type Output = Regs<<Self as SimdReg<i32>>::Reg,2>;

    #[target_feature(enable = "avx2")]
    unsafe fn add(&self, l: Regs<<Self as SimdReg<i32>>::Reg,2>, r: Regs<<Self as SimdReg<i16>>::Reg,1>)
                  -> Regs<<Self as SimdReg<i16>>::Reg,2> {
        let &[la,lb] = l.as_ref();

        let &[r] = r.as_ref();
        let &[ra,rb] = unsafe { <Self as SimdPromote<i16,i32>>::promotion(self,r) }.as_ref();

        unsafe {
            Regs::new([
                <Self as SimdAdd<i32,i32,i32>>::add(self,la,ra),
                <Self as SimdAdd<i32,i32,i32>>::add(self,lb,rb)
            ])
        }
    }
}
impl SimdSub<i8,i8,i8> for Avx2 where Self: SimdReg<i8> {
    type Lhs = <Self as SimdReg<i8>>::Reg;
    type Rhs = <Self as SimdReg<i8>>::Reg;
    type Output = <Self as SimdReg<i8>>::Reg;

    #[target_feature(enable = "avx2")]
    unsafe fn sub(&self, l: <Self as SimdReg<i8>>::Reg, r: <Self as SimdReg<i8>>::Reg) -> <Self as SimdReg<i8>>::Reg {
        _mm256_sub_epi8(l, r)
    }
}
impl SimdSub<i16,i16,i16> for Avx2 where Self: SimdReg<i16> {
    type Lhs = <Self as SimdReg<i16>>::Reg;
    type Rhs = <Self as SimdReg<i16>>::Reg;
    type Output = <Self as SimdReg<i16>>::Reg;

    #[target_feature(enable = "avx2")]
    unsafe fn sub(&self, l: <Self as SimdReg<i16>>::Reg, r: <Self as SimdReg<i16>>::Reg) -> <Self as SimdReg<i16>>::Reg {
        _mm256_sub_epi16(l, r)
    }
}
impl SimdSub<i32,i32,i32> for Avx2 where Self: SimdReg<i32> {
    type Lhs = <Self as SimdReg<i32>>::Reg;
    type Rhs = <Self as SimdReg<i32>>::Reg;
    type Output = <Self as SimdReg<i32>>::Reg;

    #[target_feature(enable = "avx2")]
    unsafe fn sub(&self, l: <Self as SimdReg<i32>>::Reg, r: <Self as SimdReg<i32>>::Reg) -> <Self as SimdReg<i32>>::Reg {
        _mm256_sub_epi32(l, r)
    }
}
impl SimdSub<f32,f32,f32> for Avx2 where Self: SimdReg<f32> {
    type Lhs = <Self as SimdReg<f32>>::Reg;
    type Rhs = <Self as SimdReg<f32>>::Reg;
    type Output = <Self as SimdReg<f32>>::Reg;

    #[target_feature(enable = "avx2")]
    unsafe fn sub(&self, l: <Self as SimdReg<f32>>::Reg, r: <Self as SimdReg<f32>>::Reg) -> <Self as SimdReg<f32>>::Reg {
        _mm256_sub_ps(l, r)
    }
}
impl SimdSub<f64,f64,f64> for Avx2 where Self: SimdReg<f64> {
    type Lhs = <Self as SimdReg<f64>>::Reg;
    type Rhs = <Self as SimdReg<f64>>::Reg;
    type Output = <Self as SimdReg<f64>>::Reg;

    #[target_feature(enable = "avx2")]
    unsafe fn sub(&self, l: <Self as SimdReg<f64>>::Reg, r: <Self as SimdReg<f64>>::Reg) -> <Self as SimdReg<f64>>::Reg {
        _mm256_sub_pd(l, r)
    }
}
impl SimdMul<i8,i8,i32> for Avx2 where Self: SimdReg<i8> + SimdReg<i32> {
    type Lhs = <Self as SimdReg<i8>>::Reg;
    type Rhs = <Self as SimdReg<i8>>::Reg;
    type Output = Regs<<Self as SimdReg<i32>>::Reg,4>;

    #[target_feature(enable = "avx2")]
    unsafe fn mul(&self, l: <Self as SimdReg<i8>>::Reg, r: <Self as SimdReg<i8>>::Reg)
        -> Regs<<Self as SimdReg<i32>>::Reg,4> {
        let &[lo,hi] = unsafe { <Self as SimdPromote<i8,i16>>::promotion(self,l) }.as_ref();
        let &[lo_r,hi_r] = unsafe { <Self as SimdPromote<i8,i16>>::promotion(self,r) }.as_ref();

        let &[lo32_lo,lo32_hi] = unsafe { <Self as SimdMul<i16,i16,i32>>::mul(self,lo,lo_r) }.as_ref();
        let &[hi32_lo,hi32_hi] = unsafe { <Self as SimdMul<i16,i16,i32>>::mul(self,hi,hi_r) }.as_ref();

        Regs::new([lo32_lo,lo32_hi,hi32_lo,hi32_hi])
    }
}
impl SimdMul<i16,i16,i32> for Avx2 where Self: SimdReg<i16> + SimdReg<i32> {
    type Lhs = <Self as SimdReg<i16>>::Reg;
    type Rhs = <Self as SimdReg<i16>>::Reg;
    type Output = Regs<<Self as SimdReg<i32>>::Reg,2>;

    #[target_feature(enable = "avx2")]
    unsafe fn mul(&self, l: <Self as SimdReg<i16>>::Reg, r: <Self as SimdReg<i16>>::Reg)
        -> Regs<<Self as SimdReg<i32>>::Reg,2> {
        unsafe {
            let prod16 = _mm256_mullo_epi16(l, r);

            <Self as SimdPromote<i16,i32>>::promotion(self,prod16)
        }
    }
}
impl SimdMul<i32,i32,i32> for Avx2 where Self: SimdReg<i32> {
    type Lhs = <Self as SimdReg<i32>>::Reg;
    type Rhs = <Self as SimdReg<i32>>::Reg;
    type Output = <Self as SimdReg<i32>>::Reg;

    #[target_feature(enable = "avx2")]
    unsafe fn mul(&self, l: <Self as SimdReg<i32>>::Reg, r: <Self as SimdReg<i32>>::Reg) -> <Self as SimdReg<i32>>::Reg {
        _mm256_mullo_epi32(l, r)
    }
}
impl SimdMul<f32,f32,f32> for Avx2 where Self: SimdReg<f32> {
    type Lhs = <Self as SimdReg<f32>>::Reg;
    type Rhs = <Self as SimdReg<f32>>::Reg;
    type Output = <Self as SimdReg<f32>>::Reg;

    #[target_feature(enable = "avx2")]
    unsafe fn mul(&self, l: <Self as SimdReg<f32>>::Reg, r: <Self as SimdReg<f32>>::Reg) -> <Self as SimdReg<f32>>::Reg {
        _mm256_mul_ps(l, r)
    }
}
impl SimdMul<f64,f64,f64> for Avx2 where Self: SimdReg<f64> {
    type Lhs = <Self as SimdReg<f64>>::Reg;
    type Rhs = <Self as SimdReg<f64>>::Reg;
    type Output = <Self as SimdReg<f64>>::Reg;

    #[target_feature(enable = "avx2")]
    unsafe fn mul(&self, l: <Self as SimdReg<f64>>::Reg, r: <Self as SimdReg<f64>>::Reg) -> <Self as SimdReg<f64>>::Reg {
        _mm256_mul_pd(l, r)
    }
}
impl SimdSplat<i8> for Avx2 where Self: SimdReg<i8> {
    #[target_feature(enable = "avx2")]
    unsafe fn splat(&self, v: i8) -> Self::Reg {
        _mm256_set1_epi8(v)
    }
}
impl SimdSplat<i16> for Avx2 where Self: SimdReg<i16> {
    #[target_feature(enable = "avx2")]
    unsafe fn splat(&self, v: i16) -> Self::Reg {
        _mm256_set1_epi16(v)
    }
}
impl SimdSplat<i32> for Avx2 where Self: SimdReg<i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn splat(&self, v: i32) -> Self::Reg {
        _mm256_set1_epi32(v)
    }
}
impl SimdSplat<f32> for Avx2 where Self: SimdReg<f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn splat(&self, v: f32) -> Self::Reg {
        _mm256_set1_ps(v)
    }
}
impl SimdSplat<f64> for Avx2 where Self: SimdReg<f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn splat(&self, v: f64) -> Self::Reg {
        _mm256_set1_pd(v)
    }
}
impl<SL,SR,SO> SimdScalarMul<SL,SR,SO> for Avx2
    where Self: SimdReg<SL> +
                SimdReg<SR> +
                SimdReg<SO> +
                SimdSplat<SL> +
                SimdMul<SL,SR,SO,Lhs=<Self as SimdReg<SL>>::Reg,Rhs=<Self as SimdReg<SR>>::Reg> {

    #[target_feature(enable = "avx2")]
    unsafe fn scalarmul(&self, l: SL, r: <Self as SimdReg<SR>>::Reg) -> <Self as SimdMul<SL,SR,SO>>::Output {
        let splat = unsafe { <Self as SimdSplat<SL>>::splat(self,l) };
        unsafe { <Self as SimdMul<SL,SR,SO>>::mul(self,splat,r) }
    }
}
impl SimdReinterpret<f32,i32> for Avx2 where Self: SimdReg<i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn reinterpret(&self, reg: <Self as SimdReg<f32>>::Reg) -> <Self as SimdReg<i32>>::Reg {
        _mm256_castps_si256(reg)
    }
}
impl SimdReinterpret<f64,i64> for Avx2 where Self: SimdReg<i64> {
    #[target_feature(enable = "avx2")]
    unsafe fn reinterpret(&self, reg: <Self as SimdReg<f64>>::Reg) -> <Self as SimdReg<i64>>::Reg {
        _mm256_castpd_si256(reg)
    }
}
impl SimdReinterpret<i32,f32> for Avx2 where Self: SimdReg<f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn reinterpret(&self, reg: <Self as SimdReg<i32>>::Reg) -> <Self as SimdReg<f32>>::Reg {
        _mm256_castsi256_ps(reg)
    }
}
impl SimdReinterpret<i64,f64> for Avx2 where Self: SimdReg<f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn reinterpret(&self, reg: <Self as SimdReg<i64>>::Reg) -> <Self as SimdReg<f64>>::Reg {
        _mm256_castsi256_pd(reg)
    }
}
impl SimdBitAnd<i8> for Avx2 where Self: SimdReg<i8> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitand(&self, l: <Self as SimdReg<i8>>::Reg, r: <Self as SimdReg<<i8 as BitsBitAnd>::Bits>>::Reg) -> <Self as SimdReg<i8>>::Reg {
        _mm256_and_si256(l, r)
    }
}
impl SimdBitAnd<i16> for Avx2 where Self: SimdReg<i16> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitand(&self, l: <Self as SimdReg<i16>>::Reg, r: <Self as SimdReg<<i16 as BitsBitAnd>::Bits>>::Reg) -> <Self as SimdReg<i16>>::Reg {
        _mm256_and_si256(l, r)
    }
}
impl SimdBitAnd<i32> for Avx2 where Self: SimdReg<i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitand(&self, l: <Self as SimdReg<i32>>::Reg, r: <Self as SimdReg<<i32 as BitsBitAnd>::Bits>>::Reg) -> <Self as SimdReg<i32>>::Reg {
        _mm256_and_si256(l, r)
    }
}
impl SimdBitAnd<f32> for Avx2 where Self: SimdReg<f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitand(&self, l: <Self as SimdReg<f32>>::Reg, r: <Self as SimdReg<<f32 as BitsBitAnd>::Bits>>::Reg) -> <Self as SimdReg<f32>>::Reg {
        unsafe {
            let lr = <Self as SimdReinterpret<f32,i32>>::reinterpret(self,l);
            let lcr = _mm256_and_si256(lr, r);

            <Self as SimdReinterpret<i32,f32>>::reinterpret(self,lcr)
        }
    }
}
impl SimdBitAnd<f64> for Avx2 where Self: SimdReg<f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitand(&self, l: <Self as SimdReg<f64>>::Reg, r: <Self as SimdReg<<f64 as BitsBitAnd>::Bits>>::Reg) -> <Self as SimdReg<f64>>::Reg {
        unsafe {
            let lr = <Self as SimdReinterpret<f64,i64>>::reinterpret(self,l);
            let lcr = _mm256_and_si256(lr, r);

            <Self as SimdReinterpret<i64,f64>>::reinterpret(self,lcr)
        }
    }
}
impl SimdBitOr<i8> for Avx2 where Self: SimdReg<i8> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitor(&self, l: <Self as SimdReg<i8>>::Reg, r: <Self as SimdReg<<i8 as BitsBitOr>::Bits>>::Reg) -> <Self as SimdReg<i8>>::Reg {
        _mm256_or_si256(l, r)
    }
}
impl SimdBitOr<i16> for Avx2 where Self: SimdReg<i16> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitor(&self, l: <Self as SimdReg<i16>>::Reg, r: <Self as SimdReg<<i16 as BitsBitOr>::Bits>>::Reg) -> <Self as SimdReg<i16>>::Reg {
        _mm256_or_si256(l, r)
    }
}
impl SimdBitOr<i32> for Avx2 where Self: SimdReg<i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitor(&self, l: <Self as SimdReg<i32>>::Reg, r: <Self as SimdReg<<i32 as BitsBitOr>::Bits>>::Reg) -> <Self as SimdReg<i32>>::Reg {
        _mm256_or_si256(l, r)
    }
}
impl SimdBitOr<f32> for Avx2 where Self: SimdReg<f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitor(&self, l: <Self as SimdReg<f32>>::Reg, r: <Self as SimdReg<<f32 as BitsBitOr>::Bits>>::Reg) -> <Self as SimdReg<f32>>::Reg {
        unsafe {
            let lr = <Self as SimdReinterpret<f32,i32>>::reinterpret(self,l);
            let lcr = _mm256_or_si256(lr, r);

            <Self as SimdReinterpret<i32,f32>>::reinterpret(self,lcr)
        }
    }
}
impl SimdBitOr<f64> for Avx2 where Self: SimdReg<f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitor(&self, l: <Self as SimdReg<f64>>::Reg, r: <Self as SimdReg<<f64 as BitsBitOr>::Bits>>::Reg) -> <Self as SimdReg<f64>>::Reg {
        unsafe {
            let lr = <Self as SimdReinterpret<f64,i64>>::reinterpret(self,l);
            let lcr = _mm256_or_si256(lr, r);

            <Self as SimdReinterpret<i64,f64>>::reinterpret(self,lcr)
        }
    }
}
impl SimdBitXor<i8> for Avx2 where Self: SimdReg<i8> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitxor(&self, l: <Self as SimdReg<i8>>::Reg, r: <Self as SimdReg<<i8 as BitsBitXor>::Bits>>::Reg) -> <Self as SimdReg<i8>>::Reg {
        _mm256_xor_si256(l, r)
    }
}
impl SimdBitXor<i16> for Avx2 where Self: SimdReg<i16> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitxor(&self, l: <Self as SimdReg<i16>>::Reg, r: <Self as SimdReg<<i16 as BitsBitXor>::Bits>>::Reg) -> <Self as SimdReg<i16>>::Reg {
        _mm256_xor_si256(l, r)
    }
}
impl SimdBitXor<i32> for Avx2 where Self: SimdReg<i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitxor(&self, l: <Self as SimdReg<i32>>::Reg, r: <Self as SimdReg<<i32 as BitsBitXor>::Bits>>::Reg) -> <Self as SimdReg<i32>>::Reg {
        _mm256_xor_si256(l, r)
    }
}
impl SimdBitXor<f32> for Avx2 where Self: SimdReg<f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitxor(&self, l: <Self as SimdReg<f32>>::Reg, r: <Self as SimdReg<<f32 as BitsBitXor>::Bits>>::Reg) -> <Self as SimdReg<f32>>::Reg {
        unsafe {
            let lr = <Self as SimdReinterpret<f32,i32>>::reinterpret(self,l);
            let lcr = _mm256_xor_si256(lr, r);

            <Self as SimdReinterpret<i32,f32>>::reinterpret(self,lcr)
        }
    }
}
impl SimdBitXor<f64> for Avx2 where Self: SimdReg<f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitxor(&self, l: <Self as SimdReg<f64>>::Reg, r: <Self as SimdReg<<f64 as BitsBitXor>::Bits>>::Reg) -> <Self as SimdReg<f64>>::Reg {
        unsafe {
            let lr = <Self as SimdReinterpret<f64,i64>>::reinterpret(self,l);
            let lcr = _mm256_xor_si256(lr, r);

            <Self as SimdReinterpret<i64,f64>>::reinterpret(self,lcr)
        }
    }
}
impl SimdBitNot<i8> for Avx2 where Self: SimdReg<i8> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitnot(&self, v: <Self as SimdReg<i8>>::Reg) -> <Self as SimdReg<i8>>::Reg {
        let mask = _mm256_set1_epi32(-1);
        _mm256_andnot_si256(v, mask)
    }
}
impl SimdBitNot<i16> for Avx2 where Self: SimdReg<i16> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitnot(&self, v: <Self as SimdReg<i16>>::Reg) -> <Self as SimdReg<i16>>::Reg {
        let mask = _mm256_set1_epi32(-1);
        _mm256_andnot_si256(v, mask)
    }
}
impl SimdBitNot<i32> for Avx2 where Self: SimdReg<i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitnot(&self, v: <Self as SimdReg<i32>>::Reg) -> <Self as SimdReg<i32>>::Reg {
        let mask = _mm256_set1_epi32(-1);
        _mm256_andnot_si256(v, mask)
    }
}
impl SimdBitNot<f32> for Avx2 where Self: SimdReg<f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitnot(&self, v: <Self as SimdReg<f32>>::Reg) -> <Self as SimdReg<f32>>::Reg {
        unsafe {
            let vr = <Self as SimdReinterpret<f32,i32>>::reinterpret(self,v);
            let mask = _mm256_set1_epi32(-1);
            let vcr = _mm256_andnot_si256(vr, mask);

            <Self as SimdReinterpret<i32,f32>>::reinterpret(self,vcr)
        }
    }
}
impl SimdBitNot<f64> for Avx2 where Self: SimdReg<f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn bitnot(&self, v: <Self as SimdReg<f64>>::Reg) -> <Self as SimdReg<f64>>::Reg {
        unsafe {
            let vr = <Self as SimdReinterpret<f64,i64>>::reinterpret(self,v);
            let mask = _mm256_set1_epi32(-1);
            let vcr = _mm256_andnot_si256(vr, mask);

            <Self as SimdReinterpret<i64,f64>>::reinterpret(self,vcr)
        }
    }
}
impl SimdShiftWidth<i8> for Avx2 where Self: SimdReg<i8> {
    #[target_feature(enable = "avx2")]
    unsafe fn shift_width(&self, w: usize) -> <Self as SimdReg<i8>>::ShiftWidth {
        _mm256_set1_epi32(w as i32)
    }
}
impl SimdShiftWidth<i16> for Avx2 where Self: SimdReg<i16> {
    #[target_feature(enable = "avx2")]
    unsafe fn shift_width(&self, w: usize) -> <Self as SimdReg<i16>>::ShiftWidth {
        _mm256_set1_epi32(w as i32)
    }
}
impl SimdShiftWidth<i32> for Avx2 where Self: SimdReg<i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn shift_width(&self, w: usize) -> <Self as SimdReg<i32>>::ShiftWidth {
        _mm256_set1_epi32(w as i32)
    }
}
impl SimdShiftWidth<f32> for Avx2 where Self: SimdReg<f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn shift_width(&self, w: usize) -> <Self as SimdReg<f32>>::ShiftWidth {
        _mm256_set1_epi32(w as i32)
    }
}
impl SimdShiftWidth<f64> for Avx2 where Self: SimdReg<f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn shift_width(&self, w: usize) -> <Self as SimdReg<f64>>::ShiftWidth {
        _mm256_set1_epi64x(w as i64)
    }
}
impl SimdShl<i16> for Avx2 where Self: SimdReg<i16> {

    #[target_feature(enable = "avx2")]
    unsafe fn shl(&self, v: <Self as SimdReg<i16>>::Reg, w: <Self as SimdReg<i16>>::ShiftWidth) -> <Self as SimdReg<i16>>::Reg {
        let &[lo,hi] = unsafe { <Self as SimdPromote<i16,i32>>::promotion(self,v) }.as_ref();

        let regs = Regs::new([
                                 unsafe { <Self as SimdShl<i32>>::shl(self,lo,w) },
                                 unsafe { <Self as SimdShl<i32>>::shl(self,hi,w) }
                             ]);

        unsafe { <Self as SimdDemote<i32,i16>>::demotion(self,regs) }
    }
}
impl SimdShl<i32> for Avx2 where Self: SimdReg<i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn shl(&self, v: <Self as SimdReg<i32>>::Reg, w: <Self as SimdReg<i32>>::ShiftWidth) -> <Self as SimdReg<i32>>::Reg {
        _mm256_sllv_epi32(v, w)
    }
}
impl SimdShl<i64> for Avx2 where Self: SimdReg<i64> {
    #[target_feature(enable = "avx2")]
    unsafe fn shl(&self, v: <Self as SimdReg<i64>>::Reg, w: <Self as SimdReg<i64>>::ShiftWidth) -> <Self as SimdReg<i64>>::Reg {
        _mm256_sllv_epi64(v, w)
    }
}
impl SimdShl<f32> for Avx2
    where Self: SimdReg<f32> +
                SimdReinterpret<i32,f32> +
                SimdReinterpret<i32,f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn shl(&self, v: <Self as SimdReg<f32>>::Reg, w: <Self as SimdReg<f32>>::ShiftWidth) -> <Self as SimdReg<f32>>::Reg {
        unsafe {
            let vr = <Self as SimdReinterpret<f32,i32>>::reinterpret(self,v);
            let rr = _mm256_sllv_epi32(vr, w);

            <Self as SimdReinterpret<i32,f32>>::reinterpret(self,rr)
        }
    }
}
impl SimdShl<f64> for Avx2 where Self: SimdReg<f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn shl(&self, v: <Self as SimdReg<f64>>::Reg, w: <Self as SimdReg<f64>>::ShiftWidth) -> <Self as SimdReg<f64>>::Reg {
        unsafe {
            let vr = <Self as SimdReinterpret<f64,i64>>::reinterpret(self,v);
            let rr = _mm256_sllv_epi64(vr, w);

            <Self as SimdReinterpret<i64,f64>>::reinterpret(self,rr)
        }
    }
}
impl SimdShr<i16> for Avx2 where Self: SimdReg<i16> {

    #[target_feature(enable = "avx2")]
    unsafe fn shr(&self, v: <Self as SimdReg<i16>>::Reg, w: <Self as SimdReg<i16>>::ShiftWidth) -> <Self as SimdReg<i16>>::Reg {
        let &[lo,hi] = unsafe { <Self as SimdPromote<i16,i32>>::promotion(self,v) }.as_ref();

        let regs = Regs::new([
            unsafe { <Self as SimdShr<i32>>::shr(self,lo,w) },
            unsafe { <Self as SimdShr<i32>>::shr(self,hi,w) }
        ]);

        unsafe { <Self as SimdDemote<i32,i16>>::demotion(self,regs) }
    }
}
impl SimdShr<i32> for Avx2 where Self: SimdReg<i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn shr(&self, v: <Self as SimdReg<i32>>::Reg, w: <Self as SimdReg<i32>>::ShiftWidth) -> <Self as SimdReg<i32>>::Reg {
        _mm256_srav_epi32(v, w)
    }
}
impl SimdShr<i64> for Avx2 where Self: SimdReg<i64> {
    #[target_feature(enable = "avx2")]
    unsafe fn shr(&self, v: <Self as SimdReg<i64>>::Reg, w: <Self as SimdReg<i64>>::ShiftWidth) -> <Self as SimdReg<i64>>::Reg {
        unsafe {
            _mm256_srav_epi64(v, w)
        }
    }
}
impl SimdShr<f32> for Avx2
    where Self: SimdReg<f32> +
                SimdReinterpret<i32,f32> +
                SimdReinterpret<i32,f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn shr(&self, v: <Self as SimdReg<f32>>::Reg, w: <Self as SimdReg<f32>>::ShiftWidth) -> <Self as SimdReg<f32>>::Reg {
        unsafe {
            let vr = <Self as SimdReinterpret<f32,i32>>::reinterpret(self,v);
            let rr = _mm256_srlv_epi32(vr, w);

            <Self as SimdReinterpret<i32,f32>>::reinterpret(self,rr)
        }
    }
}
impl SimdShr<f64> for Avx2 where Self: SimdReg<f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn shr(&self, v: <Self as SimdReg<f64>>::Reg, w: <Self as SimdReg<f64>>::ShiftWidth) -> <Self as SimdReg<f64>>::Reg {
        unsafe {
            let vr = <Self as SimdReinterpret<f64,i64>>::reinterpret(self,v);
            let rr = _mm256_srlv_epi64(vr, w);

            <Self as SimdReinterpret<i64,f64>>::reinterpret(self,rr)
        }
    }
}
impl SimdTranspose<i8,1> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn transpose<'a, const N: usize, const M: usize>(v: [Self::Reg; 1]) -> [Self::Reg; 1] {
        v
    }
}
impl SimdTranspose<i16,1> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn transpose<'a, const N: usize, const M: usize>(v: [Self::Reg; 1]) -> [Self::Reg; 1] {
        v
    }
}
impl SimdTranspose<i32,1> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn transpose<'a, const N: usize, const M: usize>(v: [Self::Reg; 1]) -> [Self::Reg; 1] {
        v
    }
}
impl SimdTranspose<i32,2> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn transpose<'a, const N: usize, const M: usize>(v: [Self::Reg; 2]) -> [Self::Reg; 2] {
        let v0 = v[0];
        let v1 = v[1];


        let lo = _mm256_unpacklo_epi32(v0,v1);
        let hi = _mm256_unpackhi_epi32(v0,v1);

        [lo,hi]
    }
}
impl SimdTranspose<f32,1> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn transpose<'a, const N: usize, const M: usize>(v: [Self::Reg; 1]) -> [Self::Reg; 1] {
        v
    }
}
impl SimdTranspose<f32,2> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn transpose<'a, const N: usize, const M: usize>(v: [Self::Reg; 2]) -> [Self::Reg; 2] {
        let v0 = v[0];
        let v1 = v[1];


        let lo = _mm256_unpacklo_ps (v0,v1);
        let hi = _mm256_unpackhi_ps (v0,v1);

        [lo,hi]
    }
}
impl SimdTranspose<f64,1> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn transpose<'a, const N: usize, const M: usize>(v: [Self::Reg; 1]) -> [Self::Reg; 1] {
        v
    }
}
impl SimdHSum<i32> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn hsum(&self, v: Self::Reg) -> i32 {
        let lo128 = _mm256_castsi256_si128(v);
        let hi128 = _mm256_extracti128_si256(v,1);

        let sum128 = _mm_add_epi32(lo128, hi128);

        let hi64 = _mm_srli_si128(sum128, 8);

        let sum64 = _mm_add_epi32(sum128, hi64);

        let hi32 = _mm_srli_si128(sum64, 4);
        let sum32 = _mm_add_epi32(sum64, hi32);

        _mm_cvtsi128_si32(sum32)
    }
}
impl SimdHSum<f32> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn hsum(&self, v: Self::Reg) -> f32 {
        let lo128 = _mm256_castps256_ps128(v);
        let hi128 = _mm256_extractf128_ps(v,1);

        let sum128 = _mm_add_ps(lo128, hi128);

        let hi64 = _mm_movehl_ps(sum128, sum128);
        let sum64 = _mm_add_ps(sum128, hi64);

        let hi32 = _mm_shuffle_ps(sum64, sum64, 0x1);
        let sum32 = _mm_add_ss(sum64, hi32);

        _mm_cvtss_f32(sum32)
    }
}
impl SimdHSum<f64> for Avx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn hsum(&self, v: Self::Reg) -> f64 {
        let lo128 = _mm256_castpd256_pd128(v);
        let hi128 = _mm256_extractf128_pd(v,1);

        let sum128 = _mm_add_pd(lo128, hi128);

        let hi64 = _mm_unpackhi_pd(sum128, sum128);
        let sum64 = _mm_add_sd(sum128, hi64);

        _mm_cvtsd_f64(sum64)
    }
}
impl SimdMulAdd<i8,i8,i32> for Avx2
    where Self: SimdMul<i8,i8,i32> +
                SimdAdd<i32,i32,i32> {
    type Acc = Regs<<Self as SimdReg<i32>>::Reg,2>;

    #[target_feature(enable = "avx2")]
    unsafe fn zero_acc(&self) -> Self::Acc {
        Regs::new([unsafe { <Self as SimdZero<i32>>::zero() };2])
    }
    #[target_feature(enable = "avx2")]
    unsafe fn mul_add(&self, l: <Self as SimdReg<i8>>::Reg, r: <Self as SimdReg<i8>>::Reg,
                acc: Self::Acc) -> Self::Acc {
        let &[acc0,acc1] = acc.as_ref();

        let &[l_lo,l_hi] = unsafe { <Self as SimdPromote<i8,i16>>::promotion(self,l) }.as_ref();
        let &[r_lo,r_hi] = unsafe { <Self as SimdPromote<i8,i16>>::promotion(self,r) }.as_ref();

        let &[acc0] = unsafe { <Self as SimdMulAdd<i16,i16,i32>>::mul_add(self,l_lo,r_lo,Regs::new([acc0])) }.as_ref();
        let &[acc1] = unsafe { <Self as SimdMulAdd<i16,i16,i32>>::mul_add(self,l_hi,r_hi,Regs::new([acc1])) }.as_ref();

        Regs::new([
            acc0,acc1
        ])
    }
}
impl SimdMulAdd<i16,i16,i32> for Avx2
    where Self: SimdMul<i16,i16,i32> +
                SimdAdd<i32,i32,i32> {
    type Acc = Regs<<Self as SimdReg<i32>>::Reg,1>;
    #[target_feature(enable = "avx2")]
    unsafe fn zero_acc(&self) -> Self::Acc {
        Regs::new([unsafe { <Self as SimdZero<i32>>::zero() };1])
    }
    #[target_feature(enable = "avx2")]
    unsafe fn mul_add(&self, l: <Self as SimdReg<i16>>::Reg, r: <Self as SimdReg<i16>>::Reg,
                acc: Self::Acc) -> Self::Acc {
        unsafe {
            let rs = _mm256_madd_epi16(l,r);

            let &[acc] = acc.as_ref();

            Regs::new([
                <Self as SimdAdd<i32,i32,i32>>::add(self,acc,rs)
            ])
        }
    }
}
impl SimdMulAdd<i32,i32,i32> for Avx2
    where Self: SimdMul<i32,i32,i32> +
                SimdAdd<i32,i32,i32> {
    type Acc = Regs<<Self as SimdReg<i32>>::Reg,1>;
    #[target_feature(enable = "avx2")]
    unsafe fn zero_acc(&self) -> Self::Acc {
        Regs::new([unsafe { <Self as SimdZero<i32>>::zero() }])
    }
    #[target_feature(enable = "avx2")]
    unsafe fn mul_add(&self, l: <Self as SimdReg<i32>>::Reg, r: <Self as SimdReg<i32>>::Reg,
               acc: Self::Acc) -> Self::Acc {
        let r = unsafe { <Self as SimdMul<i32,i32,i32>>::mul(self,l,r) };

        let &[acc] = acc.as_ref();

        unsafe { Regs::new([<Self as SimdAdd<i32,i32,i32>>::add(self,acc,r)]) }
    }
}
impl SimdMulAdd<f32,f32,f32> for Avx2 {
    type Acc = <Self as SimdReg<f32>>::Reg;
    #[target_feature(enable = "avx2")]
    unsafe fn zero_acc(&self) -> <Self as SimdMul<f32, f32, f32>>::Output {
        unsafe { <Self as SimdZero<f32>>::zero() }
    }
    #[target_feature(enable = "avx2")]
    unsafe fn mul_add(&self, l: <Self as SimdReg<f32>>::Reg, r: <Self as SimdReg<f32>>::Reg,
               acc:Self::Acc) -> Self::Acc {
        unsafe {
            _mm256_fmadd_ps(l,r,acc)
        }
    }
}
impl SimdMulAdd<f64,f64,f64> for Avx2 {
    type Acc = Regs<<Self as SimdReg<f64>>::Reg,1>;
    #[target_feature(enable = "avx2")]
    unsafe fn zero_acc(&self) -> Self::Acc {
        Regs::new([unsafe { <Self as SimdZero<f64>>::zero() }])
    }
    #[target_feature(enable = "avx2")]
    unsafe fn mul_add(&self, l: <Self as SimdReg<f64>>::Reg, r: <Self as SimdReg<f64>>::Reg,
               acc: Self::Acc) -> Self::Acc {
        unsafe {
            let &[acc] = acc.as_ref();

            Regs::new([_mm256_fmadd_pd(l,r,acc)])
        }
    }
}
impl<SL,SR,SO> SimdPartialDot<SL,SR,SO> for Avx2
    where Self: SimdMul<SL,SR,SO> +
                SimdMulAdd<SL,SR,SO> {
    type Output = <Self as SimdMulAdd<SL,SR,SO>>::Acc;
    #[target_feature(enable = "avx2")]
    unsafe fn zero_acc(&self) -> <Self as SimdPartialDot<SL,SR,SO>>::Output {
        unsafe { <Self as SimdMulAdd<SL,SR,SO>>::zero_acc(self) }
    }
    #[target_feature(enable = "avx2")]
    unsafe fn partial_dot(&self, l: <Self as SimdReg<SL>>::Reg, r: <Self as SimdReg<SR>>::Reg,
                   acc: <Self as SimdPartialDot<SL,SR,SO>>::Output)
        -> <Self as SimdPartialDot<SL,SR,SO>>::Output {
        unsafe { self.mul_add(l, r, acc) }
    }
}
impl SimdZero<i8> for Avx2 where Self: SimdReg<i8> {
    #[target_feature(enable = "avx2")]
    unsafe fn zero() -> <Self as SimdReg<i8>>::Reg {
        _mm256_setzero_si256()
    }
}
impl SimdZero<i16> for Avx2 where Self: SimdReg<i16> {
    #[target_feature(enable = "avx2")]
    unsafe fn zero() -> <Self as SimdReg<i16>>::Reg {
        _mm256_setzero_si256()
    }
}
impl SimdZero<i32> for Avx2 where Self: SimdReg<i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn zero() -> <Self as SimdReg<i32>>::Reg {
        _mm256_setzero_si256()
    }
}
impl SimdZero<f32> for Avx2 where Self: SimdReg<f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn zero() -> <Self as SimdReg<f32>>::Reg {
        _mm256_setzero_ps()
    }
}
impl SimdZero<f64> for Avx2 where Self: SimdReg<f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn zero() -> <Self as SimdReg<f64>>::Reg {
        _mm256_setzero_pd()
    }
}
impl<SL,SR,SO> SimdAddVector<SL,SR,SO> for Avx2
    where Self: SimdAdd<SL,SR,SO> +
                SimdQueryVector<SL,SR,SO,SimdAddOperator<SL,SR,SO,Avx2>,<(SL,SR,SO) as SupportedOperation>::Kind>,
                (SL,SR,SO): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn add_vector<'a,'b,const N: usize>(&self, l: VectorView<'a,SL,N>, r: VectorView<'b,SR,N>)
        -> OwnedVector<SO,N> {
        unsafe {
            self.query_vector(l, r, &SimdAddOperator::new(self))
        }
    }
}
impl<SL,SR,SO> SimdSubVector<SL,SR,SO> for Avx2
    where Self: SimdSub<SL,SR,SO> +
                SimdQueryVector<SL,SR,SO,SimdSubOperator<SL,SR,SO,Avx2>,<(SL,SR,SO) as SupportedOperation>::Kind>,
          (SL,SR,SO): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn sub_vector<'a,'b,const N: usize>(&self, l: VectorView<'a,SL,N>, r: VectorView<'b,SR,N>)
                                               -> OwnedVector<SO,N> {
        unsafe {
            self.query_vector(l, r, &SimdSubOperator::new(self))
        }
    }
}
impl<SL,SR,SO> SimdMulVector<SL,SR,SO> for Avx2
    where Self: SimdMul<SL,SR,SO> +
                SimdQueryVector<SL,SR,SO,SimdMulOperator<SL,SR,SO,Avx2>,<(SL,SR,SO) as SupportedOperation>::Kind>,
          (SL,SR,SO): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn mul_vector<'a,'b,const N: usize>(&self, l: VectorView<'a,SL,N>, r: VectorView<'b,SR,N>)
                                               -> OwnedVector<SO,N> {
        unsafe {
            self.query_vector(l, r, &SimdMulOperator::new(self))
        }
    }
}
impl<SL,SR,SO> SimdScalarMulVector<SL,SR,SO> for Avx2
    where Self: SimdMul<SL,SR,SO,Rhs=<Self as SimdReg<SR>>::Reg> +
                SimdSplat<SR> +
                SimdScalarQueryVector<SL,SR,SO,SimdScalarMulOperator<SL,SR,SO,Avx2>,<(SL,SR,SO) as SupportedOperation>::Kind>,
          SR: Copy,
          (SL,SR,SO): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn scalarmul_vector<const N: usize>(&self, l: VectorView<'_,SL,N>, r: SR) -> OwnedVector<SO,N> {
        unsafe {
            self.scalar_query_vector(l,&SimdScalarMulOperator::new(self,r))
        }
    }
}
impl<T> SimdScalarBitOrVector<T> for Avx2
    where Self: SimdBitOr<T> +
                SimdSplat<<T as BitsBitOr>::Bits> +
                SimdUnaryQueryVector<T,T, SimdScalarBitOrOperator<T,Avx2>,Homogeneous>,
          T: Copy + BitsBitOr,
          <T as BitsBitOr>::Bits: Copy,
          (T,T): SupportedOperation<Kind=Homogeneous> {
    #[target_feature(enable = "avx2")]
    unsafe fn scalar_bitor_vector<const N: usize>(&self, l: VectorView<'_, T, N>, r: <T as BitsBitOr>::Bits) -> OwnedVector<T, N> {
        unsafe {
            self.unary_query_vector(l,&SimdScalarBitOrOperator::new(self, r))
        }
    }
}
impl<T> SimdScalarBitAndVector<T> for Avx2
    where Self: SimdBitAnd<T> +
                SimdSplat<<T as BitsBitAnd>::Bits> +
                SimdUnaryQueryVector<T,T, SimdScalarBitAndOperator<T,Avx2>,Homogeneous>,
          T: Copy + BitsBitAnd,
          <T as BitsBitAnd>::Bits: Copy,
          (T,T): SupportedOperation<Kind=Homogeneous> {
    #[target_feature(enable = "avx2")]
    unsafe fn scalar_bitand_vector<const N: usize>(&self, l: VectorView<'_, T, N>, r: <T as BitsBitAnd>::Bits) -> OwnedVector<T, N> {
        unsafe {
            self.unary_query_vector(l,&SimdScalarBitAndOperator::new(self, r))
        }
    }
}
impl<T> SimdScalarBitXorVector<T> for Avx2
    where Self: SimdBitXor<T> +
                SimdSplat<<T as BitsBitXor>::Bits> +
                SimdUnaryQueryVector<T,T, SimdScalarBitXorOperator<T,Avx2>,Homogeneous>,
          T: Copy + BitsBitXor,
          <T as BitsBitXor>::Bits: Copy,
          (T,T): SupportedOperation<Kind=Homogeneous> {
    #[target_feature(enable = "avx2")]
    unsafe fn scalar_bitxor_vector<const N: usize>(&self, l: VectorView<'_, T, N>, r: <T as BitsBitXor>::Bits) -> OwnedVector<T, N> {
        unsafe {
            self.unary_query_vector(l,&SimdScalarBitXorOperator::new(self, r))
        }
    }
}
impl<T> SimdBitNotVector<T> for Avx2
    where Self: SimdBitNot<T> +
                SimdUnaryQueryVector<T,T,SimdBitNotOperator<T,Avx2>,Homogeneous>,
          T: Copy + BitsBitNot {
    #[target_feature(enable = "avx2")]
    unsafe fn bitnot_vector<const N: usize>(&self, l: VectorView<'_, T, N>) -> OwnedVector<T, N> {
        unsafe {
            self.unary_query_vector(l,&SimdBitNotOperator::new(self))
        }
    }
}
impl<T> SimdShlVector<T> for Avx2
    where Self: SimdShl<T> +
                SimdShiftWidth<T> +
                SimdUnaryQueryVector<T,T,SimdShlOperator<T,Avx2>,Homogeneous>,
          T: BitsShl + Copy {
    #[target_feature(enable = "avx2")]
    unsafe fn shl_vector<const N: usize>(&self, l: VectorView<'_, T, N>, r: usize) -> OwnedVector<T, N> {
        unsafe {
            self.unary_query_vector(l,&SimdShlOperator::new(self,r))
        }
    }
}
impl<T> SimdShrVector<T> for Avx2
    where Self: SimdShr<T> +
                SimdShiftWidth<T> +
                SimdUnaryQueryVector<T,T,SimdShrOperator<T,Avx2>,Homogeneous>,
          T: BitsShr + Copy {
    #[target_feature(enable = "avx2")]
    unsafe fn shr_vector<const N: usize>(&self, l: VectorView<'_, T, N>, r: usize) -> OwnedVector<T, N> {
        unsafe {
            self.unary_query_vector(l,&SimdShrOperator::new(self,r))
        }
    }
}
impl<T> SimdBitOrVector<T> for Avx2
    where Self: SimdReg<T,Bits=<T as BitsBitOr>::Bits> +
                SimdBitOr<T> +
                SimdBitOpQueryVector<T,SimdBitOrOperator<T,Avx2>>,
          T: BitsBitOr + Copy {
    #[target_feature(enable = "avx2")]
    unsafe fn bitor_vector<const N: usize>(&self, l: VectorView<'_, T, N>, r: VectorView<'_, <T as BitsBitOr>::Bits, N>) -> OwnedVector<T, N> {
        unsafe { self.bitop_query_vector(l,r,&SimdBitOrOperator::new(self)) }
    }
}
impl<T> SimdBitAndVector<T> for Avx2
    where Self: SimdReg<T,Bits=<T as BitsBitAnd>::Bits> +
                SimdReg<<T as BitsBitAnd>::Bits> +
                SimdBitAnd<T> +
                SimdBitOpQueryVector<T,SimdBitAndOperator<T,Avx2>>,
      T: BitsBitAnd + Copy {
    #[target_feature(enable = "avx2")]
    unsafe fn bitand_vector<const N: usize>(&self, l: VectorView<'_, T, N>, r: VectorView<'_, <T as BitsBitAnd>::Bits, N>) -> OwnedVector<T, N> {
        unsafe { self.bitop_query_vector(l,r,&SimdBitAndOperator::new(self)) }
    }
}
impl<T> SimdBitXorVector<T> for Avx2
    where Self: SimdReg<T,Bits=<T as BitsBitXor>::Bits> +
                SimdBitXor<T> +
                SimdBitOpQueryVector<T,SimdBitXorOperator<T,Avx2>>,
      T: BitsBitXor + Copy {
    #[target_feature(enable = "avx2")]
    unsafe fn bitxor_vector<const N: usize>(&self, l: VectorView<'_, T, N>, r: VectorView<'_, <T as BitsBitXor>::Bits, N>) -> OwnedVector<T, N> {
        unsafe { self.bitop_query_vector(l,r,&SimdBitXorOperator::new(self)) }
    }
}
impl<SL,SR,SO> SimdScalarMulMatrix<SL,SR,SO> for Avx2
    where Self: SimdMul<SL,SR,SO,Rhs=<Self as SimdReg<SR>>::Reg> +
                SimdSplat<SR> +
                SimdScalarQueryMatrix<SL,SR,SO,SimdScalarMulOperator<SL,SR,SO,Avx2>,<(SL,SR,SO) as SupportedOperation>::Kind>,
          SR: Copy,
          SO: Default + Copy,
          (SL,SR,SO): SupportedOperation {
    type OutputScalar = SO;
    #[target_feature(enable = "avx2")]
    unsafe fn scalar_mul_matrix<'a,const N: usize,const M: usize>(&self, l: MatrixView<'_,SL,N,M>, r: SR, acc: MatrixMutView<'a,SO,N,M>) {
        unsafe {
            self.scalar_query_matrix(l,&SimdScalarMulOperator::new(self,r),acc)
        }
    }
}
impl<SL,SR,SO> SimdScalarMulVectorInto<SL,SR,SO> for Avx2
    where Self: SimdMul<SL,SR,SO,Rhs=<Self as SimdReg<SR>>::Reg> +
                SimdSplat<SR> +
                SimdScalarQueryVectorInto<SL,SR,SO,SimdScalarMulOperator<SL,SR,SO,Avx2>,<(SL,SR,SO) as SupportedOperation>::Kind>,
          SR: Copy,
          (SL,SR,SO): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn scalarmul_vector_into<'a,const N: usize>(&self, l: &VectorView<'_,SL,N>, r: SR, acc: VectorMutView<'a,SO,N>) {
        unsafe {
            self.scalar_query_vector_into(l,acc,&SimdScalarMulOperator::new(self,r));
        }
    }
}
impl<SL,SR> SimdAddAssignVector<SL,SR> for Avx2
    where Self: SimdAdd<SL,SR,SL> +
                SimdQueryAssignVector<SL,SR,SimdAddOperator<SL,SR,SL,Avx2>,<(SL,SR,SL) as SupportedOperation>::Kind>,
          (SL,SR,SL): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn add_assign_vector<'a,const N: usize>(&self, l: VectorMutView<'a,SL,N>, r: VectorView<'_,SR,N>) {
        unsafe { <Self as SimdQueryAssignVector<SL,SR,SimdAddOperator<SL,SR,SL,Avx2>,<(SL,SR,SL) as SupportedOperation>::Kind>>::query_assign_vector(self, l, r, &SimdAddOperator::new(self)) }
    }
}
impl<SL,SR> SimdSubAssignVector<SL,SR> for Avx2
    where Self: SimdSub<SL,SR,SL> +
                SimdQueryAssignVector<SL,SR,SimdSubOperator<SL,SR,SL,Avx2>,<(SL,SR,SL) as SupportedOperation>::Kind>,
          (SL,SR,SL): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn sub_assign_vector<'a,const N: usize>(&self, l: VectorMutView<'a,SL,N>, r: VectorView<'_,SR,N>) {
        unsafe { <Self as SimdQueryAssignVector<SL,SR,SimdSubOperator<SL,SR,SL,Avx2>,<(SL,SR,SL) as SupportedOperation>::Kind>>::query_assign_vector(self, l, r, &SimdSubOperator::new(self)) }
    }
}
impl<SL,SR> SimdMulAssignVector<SL,SR> for Avx2
    where Self: SimdMul<SL,SR,SL,Rhs=<Self as SimdReg<SR>>::Reg,Output=<Self as SimdReg<SL>>::Reg> +
                SimdQueryAssignVector<SL,SR,SimdMulOperator<SL,SR,SL,Avx2>,<(SL,SR,SL) as SupportedOperation>::Kind>,
          (SL,SR,SL): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn mul_assign_vector<'a,const N: usize>(&self, l: VectorMutView<'a,SL,N>, r: VectorView<'_,SR,N>) {
        unsafe { self.query_assign_vector(l, r, &SimdMulOperator::new(self)) }
    }
}
impl<SL,SR> SimdScalarMulAssignVector<SL,SR> for Avx2
    where Self: SimdMul<SL,SR,SL,Rhs=<Self as SimdReg<SR>>::Reg,Output=<Self as SimdReg<SL>>::Reg> +
                SimdSplat<SR> +
                SimdScalarQueryAssignVector<SL,SR,SimdScalarMulOperator<SL,SR,SL,Avx2>,<(SL,SR,SL) as SupportedOperation>::Kind>,
      SR: Copy,
      SL: From<SR> + Mul<SL,Output=SL> + Copy,
      (SL,SR,SL): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn scalarmul_assign_vector<'a,const N: usize>(&self, l: VectorMutView<'a,SL,N>, r: SR) {
        unsafe {
            self.scalar_query_assign_vector(l, &SimdScalarMulOperator::new(self,r));
        }
    }
}
impl<SS,SD> SimdPromoteVector<SS,SD> for Avx2
    where Self: SimdPromote<SS,SD> +
                SimdUnaryQueryVector<SS,SD,SimdPromoteOperator<SS,SD,Avx2>,<(SS,SD) as SupportedOperation>::Kind>,
          SD: From<SS>,
          (SS,SD): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn promotion_vector<'a, const N: usize>(&self, s: VectorView<'a, SS, N>) -> OwnedVector<SD, N> {
        unsafe { self.unary_query_vector(s,&SimdPromoteOperator::new(self)) }
    }
}
impl<SS,SD> SimdDemoteVector<SS,SD> for Avx2
    where Self: SimdDemote<SS,SD> +
                SimdUnaryQueryVector<SS,SD,SimdDemoteOperator<SS,SD,Avx2>,<(SS,SD) as SupportedOperation>::Kind>,
          SS: Assume<SD>,
          (SS,SD): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn demotion_vector<'a, const N: usize>(&self, s: VectorView<'a, SS, N>) -> OwnedVector<SD, N> {
        unsafe { self.unary_query_vector(s,&SimdDemoteOperator::new(self)) }
    }
}
impl<SS,SD> SimdConvertVector<SS,SD> for Avx2
    where Self: SimdConvert<SS,SD> +
                SimdUnaryQueryVector<SS,SD,SimdConvertOperator<SS,SD,Avx2>,<(SS,SD) as SupportedOperation>::Kind>,
          SS: Assume<SD>,
          (SS,SD): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn convert_vector<'a, const N: usize>(&self, s: VectorView<'a, SS, N>) -> OwnedVector<SD, N> {
        unsafe { self.unary_query_vector(s,&SimdConvertOperator::new(self)) }
    }
}
impl<SL,SR> SimdScalarMulAssignMatrix<SL,SR> for Avx2
    where Self: SimdMul<SL,SR,SL,Rhs=<Self as SimdReg<SR>>::Reg,Output=<Self as SimdReg<SL>>::Reg> +
                SimdSplat<SR> +
                SimdScalarQueryAssignMatrix<SL,SR,SimdScalarMulOperator<SL,SR,SL,Avx2>,<(SL,SR,SL) as SupportedOperation>::Kind>,
          SR: Copy,
          SL: From<SR> + Mul<SL,Output=SL> + Copy,
          (SL,SR,SL): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn scalar_mul_assign_matrix<'a,const N: usize,const M: usize>(&self, l: MatrixMutView<'a,SL,N,M>, r: SR) {
        unsafe {
            self.scalar_query_assign_matrix(l, &SimdScalarMulOperator::new(self,r));
        }
    }
}
impl<SL,SR> SimdAddAssignMatrix<SL,SR> for Avx2
    where Self: SimdAdd<SL,SR,SL> +
                SimdQueryAssignMatrix<SL,SR,SimdAddOperator<SL,SR,SL,Avx2>,<(SL,SR,SL) as SupportedOperation>::Kind>,
          (SL,SR,SL): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn add_assign_matrix<'a,const N: usize, const M: usize>(&self, l: MatrixMutView<'a, SL, N, M>, r: MatrixView<'_, SR, N, M>) {
        unsafe { self.query_assign_matrix(l, r, &SimdAddOperator::new(self)); }
    }
}
impl<SS,SD> SimdConvertMatrix<SS,SD> for Avx2
    where Avx2: Backend + NativeBackend +
                SimdUnaryQueryMatrix<SS,SD,SimdConvertOperator<SS,SD,Avx2>,<(SS,SD) as SupportedOperation>::Kind> +
                SimdConvert<SS,SD>,
          <Self as SimdConvert<SS,SD>>::Output: Copy,
          SS: Assume<SD>,
          (SS,SD): SupportedOperation {
    #[target_feature(enable = "avx2")]
    unsafe fn convert_matrix<'a, const N: usize,const M: usize>(&self, s: MatrixView<'_, SS, N, M>, acc:MatrixMutView<'a,SD,N,M>) {
        unsafe { self.unary_query_matrix(s, acc, &SimdConvertOperator::new(self)); }
    }
}
impl<SL,SR,C> SimdLinearCombination<SL,SR,C> for Avx2
    where Self: SimdLinearCombinationKernel<SL,SR,C,<(SL,SR,SL) as SupportedOperation>::Kind>,
          (SL,SR,SL): SupportedOperation
{
    #[target_feature(enable = "avx2")]
    unsafe fn linear_combination<'a, 'b, const N: usize>(&self, acc: VectorMutView<'b,SL,N>, lines: &'a [(VectorView<'a, SR, N>, C)]) {
        unsafe { <Self as SimdLinearCombinationKernel<SL,SR,C,<(SL,SR,SL) as SupportedOperation>::Kind>>::linear_combination(self, acc, lines) }
    }
}
impl SimdDot<i8,i8,i32> for Avx2
    where Self: SimdDotKernel<i8,i8,i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn dot<'a, 'b, const N: usize>(&self, l: &VectorView<'a, i8, N>, r: VectorView<'b, i8, N>) -> i32 {
        unsafe { <Self as SimdDotKernel<i8,i8,i32>>::dot::<N,{ <Self as SimdCols<i8>>::COLS * 2 }>(self, l, r) }
    }
}
impl SimdDot<i16,i16,i32> for Avx2
    where Self: SimdDotKernel<i16,i16,i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn dot<'a, 'b, const N: usize>(&self, l: &VectorView<'a, i16, N>, r: VectorView<'b, i16, N>) -> i32 {
        unsafe { <Self as SimdDotKernel<i16,i16,i32>>::dot::<N,{ <Self as SimdCols<i16>>::COLS * 2 }>(self, l, r) }
    }
}
impl SimdDot<i32,i32,i32> for Avx2
    where Self: SimdDotKernel<i32,i32,i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn dot<'a, 'b, const N: usize>(&self, l: &VectorView<'a, i32, N>, r: VectorView<'b, i32, N>) -> i32 {
        unsafe { <Self as SimdDotKernel<i32,i32,i32>>::dot::<N,{ <Self as SimdCols<i32>>::COLS * 2 }>(self, l, r) }
    }
}
impl SimdDot<f32,f32,f32> for Avx2
    where Self: SimdDotKernel<f32,f32,f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn dot<'a, 'b, const N: usize>(&self, l: &VectorView<'a, f32, N>, r: VectorView<'b, f32, N>) -> f32 {
        unsafe { <Self as SimdDotKernel<f32,f32,f32>>::dot::<N,{ <Self as SimdCols<f32>>::COLS * 2 }>(self, l, r) }
    }
}
impl SimdDot<f64,f64,f64> for Avx2
    where Self: SimdDotKernel<f64,f64,f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn dot<'a, 'b, const N: usize>(&self, l: &VectorView<'a, f64, N>, r: VectorView<'b, f64, N>) -> f64 {
        unsafe { <Self as SimdDotKernel<f64,f64,f64>>::dot::<N,{ <Self as SimdCols<f64>>::COLS * 2 }>(self, l, r) }
    }
}
impl<SL,SR,SO> SimdMatVec<SL,SR,SO> for Avx2
    where Self: SimdZero<SO> +
                SimdPartialDot<SL,SR,SO> +
                SimdAdd<SO,SO,SO> +
                SimdHSum<SO> +
                SimdLanes<SL> +
                SimdLoad<SL> +
                SimdLoad<SR> +
                SimdPartialDot<SL,SR,SO>,
                SL: Add<SR,Output = SO> + Clone + Copy,
                SR: Clone + Copy,
                SO: From<SL> + From<SR> + Mul<SO,Output=SO> + AddAssign,
                <Self as SimdReg<SO>>::Reg: Copy {

    #[target_feature(enable = "avx2")]
    unsafe fn matvec<'a, const N: usize, const K: usize>(&self, l: MatrixView<'a, SL, N, K>, r: VectorView<'a, SR, K>, o: &mut OwnedVector<SO, N>) {
        unsafe {
            for i in 0..N {
                let mut acc = <Self as SimdPartialDot<SL,SR,SO>>::zero_acc(self);

                for k in (0..(K - K % <Self as SimdLanes<SL>>::LANES)).step_by(<Self as SimdLanes<SL>>::LANES) {
                    let lr = self.load(l.row(i).as_ref().as_ptr().add(k));
                    let rr = self.load(r.as_ref().as_ptr().add(k));

                    acc = self.partial_dot(lr,rr,acc);
                }

                let mut acc = <Self as SimdHSum<SO>>::hsum(self,acc.fold(self));

                if K % <Self as SimdLanes<SL>>::LANES != 0 {
                    for k in (K - K % <Self as SimdLanes<SL>>::LANES)..K {
                        acc += SO::from(l[i][k]) * SO::from(r[k]);
                    }
                }

                o[i] = acc;
            }
        }
    }
}
impl<SL,SR,SO> SimdVMat<SL,SR,SO> for Avx2
    where Self: SimdDot<SL,SR,SO> {
    #[target_feature(enable = "avx2")]
    unsafe fn vmat<'a,'b,const M: usize, const K: usize>(&self, l: VectorView<'a, SL, K>, r: ColumnMajorMatrix<'b, SR, K, M>, o: &mut OwnedVector<SO, M>) {
        for (o,c) in o.as_mut().iter_mut().zip(r.as_ref().chunks_exact(K)) {
            let v = VectorView::from(<& [SR;K]>::try_from(c).unwrap());

            let s = unsafe { <Self as SimdDot<SL,SR,SO>>::dot(self,&l,v) };

            *o = s;
        }
    }
}
impl<SL,SR,SO> SimdMapVMat<SL,SR,SO> for Avx2
    where Self: SimdDot<SL,SR,SO> {
    #[target_feature(enable = "avx2")]
    unsafe fn map_vmat<'a,'b,MP,MO,const M: usize, const K: usize>(&self, l: VectorView<'a, SL, K>,
                                                                   r: ColumnMajorMatrix<'b, SR, K, M>,
                                                                   mapper:MP,o: &mut OwnedVector<MO, M>) where MP: Mapper<Extent<M>,SO,MO> {
        let mut mapper = mapper;

        for (o,c) in o.as_mut().iter_mut().zip(r.as_ref().chunks_exact(K)) {
            let v = VectorView::from(<& [SR;K]>::try_from(c).unwrap());

            let s = unsafe { <Self as SimdDot<SL,SR,SO>>::dot(self,&l,v) };

            *o = mapper.map(s);
        }
    }
}
impl SimdMatMul<i8,i8,i32> for Avx2
    where Self: SimdMatMulKernel<i8,i8,i32> +
                SimdRows<i8> +
                SimdCols<i8> {
    #[target_feature(enable = "avx2")]
    unsafe fn matmul<'a, const N: usize, const M: usize, const K: usize>(&self, l: MatrixView<'a, i8, N, K>, r: ColumnMajorMatrix<'a, i8, K, M>, o: MatrixMutView<'a, i32, N, M>) {
        unsafe {
            <Self as SimdMatMulKernel<i8,i8,i32>>::matmul::<N,M,K,{ <Self as SimdRows<i8>>::ROWS },{ <Self as SimdCols<i8>>::COLS * 2}>(
                self,l,r,o
            );
        }
    }
}
impl SimdMatMul<i16,i16,i32> for Avx2
    where Self: SimdMatMulKernel<i16,i16,i32> +
                SimdRows<i16> +
                SimdCols<i16> {
    #[target_feature(enable = "avx2")]
    unsafe fn matmul<'a, const N: usize, const M: usize, const K: usize>(&self, l: MatrixView<'a, i16, N, K>, r: ColumnMajorMatrix<'a, i16, K, M>, o: MatrixMutView<'a, i32, N, M>) {
        unsafe {
            <Self as SimdMatMulKernel<i16,i16,i32>>::matmul::<N,M,K,{ <Self as SimdRows<i16>>::ROWS },{ <Self as SimdCols<i16>>::COLS * 2}>(
                self,l,r,o
            );
        }
    }
}
impl SimdMatMul<i32,i32,i32> for Avx2
    where Self: SimdMatMulKernel<i32,i32,i32> +
                SimdRows<i32> +
                SimdCols<i32> {
    #[target_feature(enable = "avx2")]
    unsafe fn matmul<'a, const N: usize, const M: usize, const K: usize>(&self, l: MatrixView<'a, i32, N, K>, r: ColumnMajorMatrix<'a, i32, K, M>, o: MatrixMutView<'a, i32, N, M>) {
        unsafe {
            <Self as SimdMatMulKernel<i32,i32,i32>>::matmul::<N,M,K,{ <Self as SimdRows<i32>>::ROWS },{ <Self as SimdCols<i32>>::COLS * 2}>(
                self,l,r,o
            );
        }
    }
}
impl<OP,SL,SR,SO> SimdCombinationQueryVector<OP,SL,SR,SO> for Avx2
    where Self: Backend +
                SimdCombinationQueryVectorKernel<<OP as ToSimdBinaryOperator<Self>>::NativeOperator,SL,SR,SO>,
          OP: BinaryOperator<Lhs=SL,Rhs=SR,Output=SO> + ToSimdBinaryOperator<Self>,
          <OP as ToSimdBinaryOperator<Self>>::NativeOperator: SimdBinaryOperator<Self,SL,SR,ScalarOutput=SO>,
          SL: Copy,
          SR: Copy,
          SO: Default + Copy {
    #[target_feature(enable = "avx2")]
    unsafe fn combination_query_vector<'a, 'b, const N: usize>(
        &self, l: VectorView<'a, SL, N>, r: VectorView<'b, SR, N>, operator: OP
    ) -> OwnedVector<SO,N> {
        self.combination_query_vector_kernel::<N,{ <Self as SimdLanes<i8>>::LANES }>(l, r, operator.to_simd_operator(self))
    }
}
impl<OP,SI,SO> SimdUnaryCombinationQueryVector<OP,SI,SO> for Avx2
    where Self: Backend +
                SimdUnaryCombinationQueryVectorKernel<<OP as ToSimdUnaryOperator<Avx2>>::NativeOperator,SI,SO>,
          OP: UnaryOperator<Input=SI,Output=SO> + ToSimdUnaryOperator<Avx2>,
          SI: Copy,
          SO: Default + Copy {
    #[target_feature(enable = "avx2")]
    unsafe fn unary_combination_query_vector<'a, const N: usize>(
        &self, i: VectorView<'a, SI, N>, operator: OP
    ) -> OwnedVector<SO,N> {
        self.unary_combination_query_vector_kernel::<N,{ <Self as SimdLanes<i8>>::LANES }>(i, operator.to_simd_operator(self))
    }
}
impl SimdMatMul<f32,f32,f32> for Avx2
    where Self: SimdMatMulKernel<f32,f32,f32> +
                SimdRows<f32> +
                SimdCols<f32> {
    #[target_feature(enable = "avx2")]
    unsafe fn matmul<'a, const N: usize, const M: usize, const K: usize>(&self, l: MatrixView<'a, f32, N, K>, r: ColumnMajorMatrix<'a, f32, K, M>, o: MatrixMutView<'a, f32, N, M>) {
        unsafe {
            <Self as SimdMatMulKernel<f32,f32,f32>>::matmul::<N,M,K,{ <Self as SimdRows<f32>>::ROWS },{ <Self as SimdCols<f32>>::COLS * 2}>(
                self,l,r,o
            );
        }
    }
}
impl SimdMatMul<f64,f64,f64> for Avx2
    where Self: SimdMatMulKernel<f64,f64,f64> +
                SimdRows<f64> +
                SimdCols<f64> {
    #[target_feature(enable = "avx2")]
    unsafe fn matmul<'a, const N: usize, const M: usize, const K: usize>(&self, l: MatrixView<'a, f64, N, K>, r: ColumnMajorMatrix<'a, f64, K, M>, o: MatrixMutView<'a, f64, N, M>) {
        unsafe {
            <Self as SimdMatMulKernel<f64,f64,f64>>::matmul::<N,M,K,{ <Self as SimdRows<f64>>::ROWS },{ <Self as SimdCols<f64>>::COLS * 2}>(
                self,l,r,o
            );
        }
    }
}
impl<SL,SR,SO> SimdResolveBinaryOperator<AddOperator<SL,SR,SO>,SL,SR,SO> for Avx2
    where Self: Backend + NativeBackend + Clone,
          SO: From<SL> + From<SR> + Add<SO,Output=SO> + Copy,
          SimdQueryAddOperator<SL,SR,SO,Self>: SimdBinaryOperator<Self,SL,SR,ScalarOutput=SO> {
    type NativeOperator = SimdQueryAddOperator<SL,SR,SO,Self>;
    #[inline(always)]
    fn resolve_operator(&self,_: &AddOperator<SL,SR,SO>) -> Self::NativeOperator {
        SimdQueryAddOperator::new(self)
    }
}
impl<P,SL,SR> SimdResolvePartialBinaryOperator<P,ShrOperator<P,i32>,SL,SR,i32> for Avx2
    where Self: Backend + NativeBackend +
                SimdReg<i32> +
                SimdShiftWidth<i32> +
                SimdShr<i32> +
                Clone,
          P: ToSimdBinaryOperator<Self>,
          <P as ToSimdBinaryOperator<Self>>::NativeOperator: SimdBinaryOperator<Self,SL,SR,Output=Regs<<Self as SimdReg<i32>>::Reg,4>,ScalarOutput=i32> {
    type NativeOperator = SimdQueryShrOperator<Self,<P as ToSimdBinaryOperator<Self>>::NativeOperator,Regs<<Self as SimdReg<i32>>::Reg,4>,i32>;
    #[inline(always)]
    fn resolve_operator(&self,parent_operator:<P as ToSimdBinaryOperator<Self>>::NativeOperator, operator: &ShrOperator<P,i32>) -> Self::NativeOperator {
        parent_operator.compose(|p| SimdQueryShrOperator::new(self, p, operator.width))
    }
}
impl<P,SL,SR> SimdResolvePartialBinaryOperator<P,DemoteOperator<P,i8>,SL,SR,i8> for Avx2
    where Self: Backend + NativeBackend +
                SimdReg<i32> +
                Clone,
          SL: Copy,
          SR: Copy,
          P: ToSimdBinaryOperator<Self>,
          <P as ToSimdBinaryOperator<Self>>::NativeOperator: SimdBinaryOperator<Self,SL,SR,Output=Regs<<Self as SimdReg<i32>>::Reg,4>,ScalarOutput=i32> {
    type NativeOperator = SimdQueryDemoteOperator<Self,<P as ToSimdBinaryOperator<Self>>::NativeOperator,Regs<<Self as SimdReg<i32>>::Reg,4>,Regs<<Self as SimdReg<i8>>::Reg,1>,i32,i8>;
    #[inline(always)]
    fn resolve_operator(&self,parent_operator:<P as ToSimdBinaryOperator<Self>>::NativeOperator, _: &DemoteOperator<P,i8>) -> Self::NativeOperator {
        parent_operator.compose(|p| SimdQueryDemoteOperator::new(self, p))
    }
}
impl<P,SL,SR> SimdResolvePartialBinaryOperator<P,ScalarAddOperator<P,i32>,SL,SR,i32> for Avx2
    where Self: Backend + NativeBackend +
                SimdReg<i32> +
                SimdSplat<i32> +
                SimdAdd<i32,i32,i32> + Clone,
          P: ToSimdBinaryOperator<Self>,
          <P as ToSimdBinaryOperator<Self>>::NativeOperator: SimdBinaryOperator<Self,SL,SR,Output=Regs<<Self as SimdReg<i32>>::Reg,4>,ScalarOutput=i32> {
    type NativeOperator = SimdQueryScalarAddOperator<Self,<P as ToSimdBinaryOperator<Self>>::NativeOperator,Regs<<Self as SimdReg<i32>>::Reg,4>,i32,i32,i32>;
    #[inline(always)]
    fn resolve_operator(&self,parent_operator:<P as ToSimdBinaryOperator<Self>>::NativeOperator, operator: &ScalarAddOperator<P,i32>) -> Self::NativeOperator {
        parent_operator.compose(|p| SimdQueryScalarAddOperator::new(self, p, operator.value))
    }
}
impl SimdResolveUnaryOperator<UnaryInputOperator<i32>,i32,i32> for Avx2
    where Self: Backend + NativeBackend + Clone +
                SimdReg<i32> {
    type NativeOperator = SimdQueryUnaryInputOperator<Self,Regs<<Self as SimdReg<i32>>::Reg,4>,i32>;
    #[inline(always)]
    fn resolve_operator(&self,_: &UnaryInputOperator<i32>) -> Self::NativeOperator {
        SimdQueryUnaryInputOperator::new(self)
    }
}
impl<P,SL> SimdResolvePartialUnaryOperator<P,ShrOperator<P,i32>,SL,i32> for Avx2
    where Self: Backend + NativeBackend +
                SimdReg<i32> +
                SimdShiftWidth<i32> +
                SimdShr<i32> +
                Clone,
          P: ToSimdUnaryOperator<Self>,
          <P as ToSimdUnaryOperator<Self>>::NativeOperator: SimdUnaryOperator<Self,SL,Output=Regs<<Self as SimdReg<i32>>::Reg,4>,ScalarOutput=i32> {
    type NativeOperator = SimdQueryShrOperator<Self,<P as ToSimdUnaryOperator<Self>>::NativeOperator,Regs<<Self as SimdReg<i32>>::Reg,4>,i32>;
    #[inline(always)]
    fn resolve_operator(&self,parent_operator:<P as ToSimdUnaryOperator<Self>>::NativeOperator, operator: &ShrOperator<P,i32>) -> Self::NativeOperator {
        parent_operator.compose(|p| SimdQueryShrOperator::new(self, p, operator.width))
    }
}
impl<P,SL> SimdResolvePartialUnaryOperator<P,DemoteOperator<P,i8>,SL,i8> for Avx2
    where Self: Backend + NativeBackend +
                SimdReg<i32> +
                Clone,
          SL: Copy,
          P: ToSimdUnaryOperator<Self>,
          <P as ToSimdUnaryOperator<Self>>::NativeOperator: SimdUnaryOperator<Self,SL,Output=Regs<<Self as SimdReg<i32>>::Reg,4>,ScalarOutput=i32> {
    type NativeOperator = SimdQueryDemoteOperator<Self,<P as ToSimdUnaryOperator<Self>>::NativeOperator,Regs<<Self as SimdReg<i32>>::Reg,4>,Regs<<Self as SimdReg<i8>>::Reg,1>,i32,i8>;
    #[inline(always)]
    fn resolve_operator(&self,parent_operator:<P as ToSimdUnaryOperator<Self>>::NativeOperator, _: &DemoteOperator<P,i8>) -> Self::NativeOperator {
        parent_operator.compose(|p| SimdQueryDemoteOperator::new(self, p))
    }
}
impl<P,SL> SimdResolvePartialUnaryOperator<P,ScalarAddOperator<P,i32>,SL,i32> for Avx2
    where Self: Backend + NativeBackend +
                SimdReg<i32> +
                SimdSplat<i32> +
                SimdAdd<i32,i32,i32> + Clone,
          P: ToSimdUnaryOperator<Self>,
          <P as ToSimdUnaryOperator<Self>>::NativeOperator: SimdUnaryOperator<Self,SL,Output=Regs<<Self as SimdReg<i32>>::Reg,4>,ScalarOutput=i32> {
    type NativeOperator = SimdQueryScalarAddOperator<Self,<P as ToSimdUnaryOperator<Self>>::NativeOperator,Regs<<Self as SimdReg<i32>>::Reg,4>,i32,i32,i32>;
    #[inline(always)]
    fn resolve_operator(&self,parent_operator:<P as ToSimdUnaryOperator<Self>>::NativeOperator, operator: &ScalarAddOperator<P,i32>) -> Self::NativeOperator {
        parent_operator.compose(|p| SimdQueryScalarAddOperator::new(self, p, operator.value))
    }
}
