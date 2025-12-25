//! Core types and traits for the praxagoras computational biology platform.
//!
//! This crate provides the foundational abstractions for:
//! - S-entropy coordinate systems
//! - Categorical completion mechanisms
//! - Oscillatory dynamics primitives
//! - Configuration space representations

#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod entropy;
pub mod categorical;
pub mod oscillator;
pub mod config;

/// Result type for praxagoras operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Error types for praxagoras operations.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Invalid S-entropy coordinate.
    #[error("invalid S-entropy coordinate: {0}")]
    InvalidEntropy(String),
    
    /// Partition operation undefined.
    #[error("partition operation undefined: {0}")]
    PartitionUndefined(String),
    
    /// Phase lock lost.
    #[error("phase lock lost between oscillators")]
    PhaseLockLost,
    
    /// Configuration space error.
    #[error("configuration space error: {0}")]
    ConfigurationSpace(String),
}

