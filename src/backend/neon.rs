//! Implementation of SIMD Operations Using Neon

use crate::backend::common::Backend;
use crate::error::InstantiationError;
use crate::traits::NativeBackend;

/// Neon Backend
#[derive(Clone)]
pub struct Neon {

}
impl Backend for Neon {
    #[inline(always)]
    fn new() -> Result<Self,InstantiationError> {
        Ok(Neon {})
    }
}
impl NativeBackend for Neon {}
