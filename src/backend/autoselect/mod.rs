//! Automatically select the best backend for the current CPU.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::backend::avx2::Avx2;
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
use crate::backend::neon::Neon;
use crate::backend::common::Backend;
use crate::error::InstantiationError;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod x86;
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
pub mod arm;

/// The selected backend.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[derive(Clone)]
pub enum SelectedBackend {
    Avx2(Avx2)
}
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
#[derive(Clone)]
pub enum SelectedBackend {
    Neon(Neon)
}
/// The auto-selected backend.
#[derive(Clone)]
pub struct AutoSelect {
    /// The selected backend.
    pub(crate) selected: SelectedBackend
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl Backend for AutoSelect {
    #[inline(always)]
    fn new() -> Result<Self, InstantiationError> {
        if is_x86_feature_detected!("avx2") {
            let backend = Avx2::new()?;

            Ok(AutoSelect {
                selected: SelectedBackend::Avx2(backend)
            })
        } else {
            Err(InstantiationError::NotSupportingError)
        }
    }
}
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
impl Backend for AutoSelect {
    #[inline(always)]
    fn new() -> Result<Self, InstantiationError> {
        #[cfg(target_arch = "aarch64")]
        {
            let backend = Neon::new()?;

            return Ok(AutoSelect {
                selected: SelectedBackend::Neon(backend)
            })
        }

        #[cfg(target_arch = "arm")]
        if std::is_arm_feature_detected!("neon") {
            let backend = Neon::new()?;

            Ok(AutoSelect {
                selected: SelectedBackend::Neon(backend)
            })
        } else {
            Err(InstantiationError::NotSupportingError)
        }
    }
}
impl AutoSelect {
    #[inline(always)]
    pub fn selected_backend(&self) -> SelectedBackend {
        self.selected.clone()
    }
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[cfg(test)]
impl From<Avx2> for AutoSelect {
    #[inline(always)]
    fn from(value: Avx2) -> Self {
        AutoSelect {
            selected: SelectedBackend::Avx2(value)
        }
    }
}
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
#[cfg(test)]
impl From<Neon> for AutoSelect {
    #[inline(always)]
    fn from(value: Neon) -> Self {
        AutoSelect {
            selected: SelectedBackend::Neon(value)
        }
    }
}
