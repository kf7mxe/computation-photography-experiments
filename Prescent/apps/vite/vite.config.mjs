import { defineConfig } from 'vite'

// Ports come from the environment so the testing scripts can override them.
// Defaults match testing/start-frontend.sh (8941) and the test backend (8081).
const frontendPort = parseInt(process.env.FRONTEND_PORT || '8941')
const backendPort = parseInt(process.env.BACKEND_PORT || '8081')

export default defineConfig({
    root: "kotlin",
    server: {
        host: true,
        port: frontendPort,
        strictPort: true,
        allowedHosts: ["*"],
        proxy: {
            '/api': {
                target: `http://localhost:${backendPort}`,
                rewrite: (path) => path.replace(/^\/api/, ''),
                ws: true,
            }
        }
    },
})
