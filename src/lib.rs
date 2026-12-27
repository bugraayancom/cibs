pub mod audio;
pub mod config;
pub mod engine;
pub mod error;
pub mod formats;
pub mod glossary;
pub mod live;
pub mod mel;
pub mod offline;
pub mod prompt;
#[cfg(any(feature = "mlx", feature = "tch"))]
pub mod tensor;
pub mod tokenizer;

#[cfg(feature = "mlx")]
pub mod backend_mlx;
#[cfg(feature = "mlx")]
pub mod decoder;
#[cfg(feature = "mlx")]
pub mod encoder;
#[cfg(feature = "mlx")]
pub mod generate;
#[cfg(feature = "mlx")]
pub mod qlinear;
#[cfg(feature = "mlx")]
pub mod weights;

#[cfg(feature = "mlx")]
pub mod asr;
#[cfg(feature = "mlx")]
pub mod translate;

#[cfg(feature = "tch")]
pub mod backend_tch;

#[cfg(feature = "tch")]
compile_error!(
    "the `tch` (libtorch) backend is not implemented yet; build with `--features mlx` instead"
);

#[cfg(not(any(feature = "mlx", feature = "cpu", feature = "tch")))]
compile_error!("bir arka uç seçin: `mlx` (Apple Silicon) ya da `cpu` (Windows/Linux)");

pub use config::ModelConfig;
pub use error::{Error, Result};
