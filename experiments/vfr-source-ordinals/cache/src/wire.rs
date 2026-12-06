#[derive(serde::Serialize, serde::Deserialize)]
pub struct DecodedVideoMetadata {
    pub source_fps: f64,
    pub source_duration: f64,
    pub sampled_timestamps: Vec<f64>,
}
