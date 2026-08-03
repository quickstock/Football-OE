/**
 * Static export only: no API routes, no server-side fetching, no runtime
 * dependency on the Python side. `next build` writes a self-contained `out/`
 * directory that Vercel (or any static host) serves as-is.
 *
 * @type {import('next').NextConfig}
 */
const nextConfig = {
  output: 'export',
  // Pin the workspace root: an unrelated lockfile at ~/package-lock.json
  // otherwise makes Next.js guess (and warn) about the project root.
  turbopack: {
    root: __dirname,
  },
}

module.exports = nextConfig
