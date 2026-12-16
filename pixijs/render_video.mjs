import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { json } from 'node:stream/consumers'
import { pipeline } from 'node:stream/promises'
import { fileURLToPath } from 'node:url'
import puppeteer from 'puppeteer'
import { setup } from './chemotaxis.mjs'

// Stream one lossless frame at a time. Rendering speed does not affect playback.
async function* frames(page, count) {
    for (let i = 0; i < count; i++) {
        const png = await page.evaluate(index => window.drawFrame(index), i)
        yield Buffer.from(png, 'base64')
    }
}

const scene = await json(process.stdin)
const pixi = new URL('./node_modules/pixi.js/dist/pixi.min.js', import.meta.url)
const browser = await puppeteer.launch({ headless: 'shell' })
try {
    const page = await browser.newPage()
    await page.addScriptTag({ path: fileURLToPath(pixi) })
    await page.evaluate(setup, scene)

    const encoder = spawn('ffmpeg', [
        '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(scene.fps), '-i', 'pipe:0',
        '-c:v', 'libx264', '-crf', '16', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', process.argv[2],
    ], { stdio: ['pipe', 'ignore', 'inherit'] })
    const [[code]] = await Promise.all([
        once(encoder, 'close'),
        pipeline(frames(page, scene.time.length), encoder.stdin),
    ])
    if (code !== 0) throw new Error(`FFmpeg exited with code ${code}`)
} finally {
    await browser.close()
}
