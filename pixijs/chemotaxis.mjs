// Puppeteer runs this function in a blank page with the local PixiJS bundle.
export async function setup(scene) {
    const { time, positions, tumbling, radius, sMax } = scene
    const n = tumbling[0].length
    const app = new PIXI.Application()
    await app.init({
        width: 1280, height: 720, resolution: 1.5, background: '#0a1421',
        preference: 'canvas', autoStart: false, antialias: true,
    })

    const white = '#f1f7fb', muted = '#a2b9cf', grid = '#263a50'
    const cyan = '#57dfca', amber = '#ffad56'
    const graphics = () => app.stage.addChild(new PIXI.Graphics())
    function label(text, x, y, size, fill = white, align = 0, weight = 'normal') {
        const item = new PIXI.Text({
            text, style: { fontFamily: 'Arial', fontSize: size, fill, fontWeight: weight },
        })
        item.anchor.set(align, 0.5)
        item.position.set(x, y)
        return app.stage.addChild(item)
    }
    async function image(url, x, y, width, height) {
        const img = new Image()
        img.src = url
        await img.decode()
        const sprite = PIXI.Sprite.from(img)
        sprite.position.set(x, y)
        sprite.setSize(width, height)
        app.stage.addChild(sprite)
    }

    label('Population chemotaxis', 42, 44, 32, white, 0, 'bold')
    label(`${n} ${n === 1 ? 'bacterium' : 'bacteria'}   ·   ${scene.fieldName} field`, 432, 45, 20, muted)
    const clock = label('', 1238, 44, 28, white, 1, 'bold')
    graphics().moveTo(42, 84).lineTo(1238, 84).stroke({ color: grid, width: 1.5 })
    graphics().moveTo(624, 112).lineTo(624, 680).stroke({ color: grid, width: 1 })

    // Screen y increases downward. The first row of the field is at y = +radius.
    const cx = 312, cy = 368, r = 256
    await image(scene.field, cx - r, cy - r, 2 * r, 2 * r)
    graphics().circle(cx, cy, r).stroke({ color: '#6389a6', width: 1.5 })
    const x = (i, b) => cx + positions[i][0][b] * r / radius
    const y = (i, b) => cy - positions[i][1][b] * r / radius
    graphics().rect(48, 614, r / 5, 3).fill(white)
    label(`${radius / 5} µm`, 48, 596, 17)

    const outline = { color: '#092033', width: 1.4 }
    const run = new PIXI.GraphicsContext().roundRect(-6, -2.7, 12, 5.4, 2.7).fill(white).stroke(outline)
    const tumble = new PIXI.GraphicsContext().circle(0, 0, 4.5).fill(amber).stroke(outline)
    function marker(context, x, y) {
        const shape = new PIXI.Graphics(context)
        shape.position.set(x, y)
        return app.stage.addChild(shape)
    }
    marker(run, 59, 671).scale.set(1.6)
    label('Run', 80, 671, 18)
    marker(tumble, 164, 671).scale.set(1.6)
    label('Tumble', 182, 671, 18)
    label('Attractant S', 298, 671, 18, muted)
    label('0', 421, 671, 17)
    await image(scene.scale, 441, 665, 105, 12)
    label(String(sMax), 556, 671, 17)

    const trails = graphics()
    const cells = Array.from({ length: n }, () => marker(run, 0, 0))
    function drawPopulation(i) {
        trails.clear()
        cells.forEach((cell, b) => {
            cell.position.set(x(i, b), y(i, b))
            cell.context = tumbling[i][b] ? tumble : run
            // Use the direction of travel for the rod, retaining it while stationary.
            const j = Math.max(0, i - 1), k = i === 0 ? 1 : i
            const dx = x(k, b) - x(j, b), dy = y(k, b) - y(j, b)
            if (Math.hypot(dx, dy) > 0.001) cell.rotation = Math.atan2(dy, dx)
            trails.moveTo(x(i, b), y(i, b))
            for (let t = i - 1; t >= Math.max(0, i - scene.fps); t -= 3) {
                trails.lineTo(x(t, b), y(t, b))
            }
        })
        trails.stroke({ color: white, width: 1.7, alpha: 0.36 })
    }

    function chart(title, top, values, maximum, { color, digits, width }) {
        const left = 704, right = 1228, height = 176, bottom = top + height
        const start = time[0], duration = time.at(-1) - start
        const px = i => left + (right - left) * (time[i] - start) / duration
        const py = i => bottom - height * values[i] / maximum
        label(title, left, top - 37, 23, white, 0, 'bold')
        const value = label('', right, top - 37, 25, color, 1, 'bold')
        const axes = graphics()
        for (let i = 0; i <= 4; i++) {
            const y = bottom - height * i / 4
            axes.moveTo(left, y).lineTo(right, y)
            label(String(+(maximum * i / 4).toPrecision(3)), left - 15, y, 16, muted, 1)
        }
        for (let i = 0; i <= 5; i++) {
            const x = left + (right - left) * i / 5
            axes.moveTo(x, top).lineTo(x, bottom)
            label(String(+(start + duration * i / 5).toPrecision(4)), x, bottom + 22, 16, muted, 0.5)
        }
        axes.stroke({ color: grid, width: 1 })
        const trace = graphics()
        const cursor = graphics()
        return i => {
            value.text = values[i].toFixed(digits)
            trace.clear().moveTo(px(0), py(0))
            for (let j = 1; j <= i; j++) trace.lineTo(px(j), py(j))
            trace.stroke({ color, width, join: 'round' })
            cursor.clear().moveTo(px(i), top).lineTo(px(i), bottom)
                .stroke({ color, width: 1.5, alpha: 0.45 })
                .circle(px(i), py(i), 5).fill(color).stroke({ color: white, width: 1.5 })
        }
    }
    const drawMean = chart('Mean S(t)', 158, scene.meanS, sMax, { color: cyan, digits: 3, width: 2.8 })
    const drawProbability = chart('P(tumble)', 440, scene.pTumble, 1, { color: amber, digits: 2, width: 1.3 })
    label('Time (s)', 966, 679, 18, muted, 0.5)

    window.drawFrame = i => {
        clock.text = `${time[i].toFixed(2)} s`
        drawPopulation(i)
        drawMean(i)
        drawProbability(i)
        app.render()
        return app.canvas.toDataURL('image/png').split(',')[1]
    }
}
