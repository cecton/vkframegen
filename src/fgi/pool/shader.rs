use std::collections::HashMap;
use std::sync::Mutex;

use ash::vk;

use crate::fgi::core::pipeline::Pipeline;
use crate::fgi::core::shadermodule::ShaderModule;
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::pool::lock;
use crate::fgi::shaders_blob;

/// Pool of shader modules and pipelines, C++-reference mirror: caches by
/// name, retrieving bytecode via the embedded blob module.
#[derive(Default)]
pub struct ShaderPool {
    shaders: Mutex<HashMap<String, ShaderModule>>,
    /// keyed by (shader name, entry point name)
    pipelines: Mutex<HashMap<(String, String), Pipeline>>,
}

impl ShaderPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Retrieve a shader module by name or create it from the embedded blob.
    pub fn get_shader(
        &self,
        device: &Device,
        name: &str,
        types: &[(usize, vk::DescriptorType)],
    ) -> Result<ShaderModule> {
        let shaders = lock(&self.shaders)?;
        if let Some(shader) = shaders.get(name) {
            return Ok(shader.clone());
        }
        drop(shaders);

        let bytecode = shaders_blob::blob(name).ok_or_else(|| {
            VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                format!("No shader source registered for name '{name}'"),
            )
        })?;
        if bytecode.is_empty() {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                format!("Shader code is empty: {name}"),
            ));
        }

        let shader = ShaderModule::new(device, bytecode, types)?;
        lock(&self.shaders)?.insert(name.to_owned(), shader.clone());
        Ok(shader)
    }

    /// Retrieve a pipeline by name or create it from the matching shader.
    ///
    /// The entry point comes from the shader table (`shaders_blob::entry`)
    /// rather than from the caller: it is a property of the module that
    /// ships, and the passes would otherwise each have to repeat it.
    pub fn get_pipeline(&self, device: &Device, name: &str) -> Result<Pipeline> {
        let entry_point = shaders_blob::entry(name).ok_or_else(|| {
            VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                format!("No entry point registered for shader '{name}'"),
            )
        })?;
        let key = (name.to_owned(), entry_point.to_string_lossy().into_owned());
        let pipelines = lock(&self.pipelines)?;
        if let Some(pipeline) = pipelines.get(&key) {
            return Ok(pipeline.clone());
        }
        drop(pipelines);

        let shader = self.get_shader(device, name, &[])?;
        let pipeline = Pipeline::new(device, &shader, entry_point)?;
        lock(&self.pipelines)?.insert(key, pipeline.clone());
        Ok(pipeline)
    }
}
