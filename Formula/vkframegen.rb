class Vkframegen < Formula
  desc "Vulkan layer for frame generation, with its launcher"
  homepage "https://github.com/cecton/vkframegen"
  # .github/workflows/release.yml rewrites url, version and sha256 on each
  # release; the line shapes must stay as they are for its sed to match
  url "https://github.com/cecton/vkframegen/releases/download/v0.1.0/vkframegen-x86_64-linux.tar.gz"
  version "0.1.0"
  sha256 "ddf175dc8f6c614c1b961e77eba322217d468ebe45cbcaa8dc7cf9089e1af73f"
  license any_of: ["MIT", "Apache-2.0"]

  depends_on arch: :x86_64
  depends_on :linux

  def install
    # bin/vkframegen finds the layer at ../share/vulkan/explicit_layer.d from
    # its resolved location, which is this keg once brew's symlink is followed
    (share/"vulkan/explicit_layer.d").install "libvkframegen.so", "VkLayer_vkframegen.json"
    bin.install "bin/vkframegen"
    doc.install "LICENSE-MIT", "LICENSE-APACHE", "THIRD-PARTY-NOTICES.md"
  end

  def caveats
    <<~EOS
      In Steam, use this launch option:
        vkframegen %command%
      If Steam does not find it, write the full path:
        #{HOMEBREW_PREFIX}/bin/vkframegen %command%
    EOS
  end

  test do
    assert_match "usage: vkframegen", shell_output("#{bin}/vkframegen --help")
    assert_path_exists share/"vulkan/explicit_layer.d/VkLayer_vkframegen.json"
  end
end
