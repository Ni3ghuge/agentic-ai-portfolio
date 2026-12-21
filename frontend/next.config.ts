import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Produces a small self-contained server for the Docker image.
  output: "standalone",
  // Gzip can buffer Server-Sent Events; the streams must reach the browser immediately.
  compress: false,
  eslint: { ignoreDuringBuilds: true },
};

export default nextConfig;
