//! Unified Dual-Brain Character Network + 4-Module Mind inside Orchord's "Her" section.
//!
//! 100% CPU/RAM neural primitives, Bradley-Terry reward learning, RND curiosity,
//! A2C instinct policy, 4-module WAL SQLite persistence (`.charnet` portable bundles),
//! single-pass Best-of-4 Cortex gate over HTTP `llama-server`, and 0%-GPU UI.

pub mod arena;
pub mod autotrain;
pub mod drives;
pub mod embedder;
pub mod footprint;
pub mod forge;
pub mod lora_lab;
pub mod memory;
pub mod nn;
pub mod playground;
pub mod policy;
pub mod reward_net;
pub mod rnd;
pub mod runner;
pub mod synth;
pub mod tools;
pub mod ui;
pub mod web;
