import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from math import floor, ceil



class Scene:
    def __init__(self, filename):

        self.v = []
        self.f = []

        file = open(filename)

        for s in file:
            s_spl = s.split()
            if (s_spl[0] == 'v'):
                self.v.append([float(i) for i in s_spl[1:4]])
            if (s_spl[0] == 'f'):
                self.f.append([int(i.split('/')[0]) for i in s_spl[1:4]])


class Renderer:
    def __init__(self, height, width, channels, scale, scope_x, scope_y, pistachio):
        self.height = height
        self.width = width
        self.channels = channels
        self.scale = scale
        self.scope_x = scope_x
        self.scope_y = scope_y
        self.pistachio = pistachio

        self.img_mat = img_mat = np.zeros((self.height, self.width, self.channels), dtype=np.uint8)
        self.z_buf = np.full((self.height, self.width), np.inf, dtype=np.float32)

    def render(self, scene):
        self.img_mat[...]=0
        self.z_buf[...]=np.inf
        render_model(scene.f, scene.v, self.scale, self.scope_x, self.scope_y, self.pistachio, self.img_mat, self.z_buf)


def render_model(f, v, scale, scope_x, scope_y, pistachio, img_mat, z_buf):
    for i in f:
        x0 = v[(i[0]) - 1][2]
        y0 = v[(i[0]) - 1][1]
        z0 = -v[(i[0]) - 1][0]

        px0 = x0 * scale + scope_x
        py0 = -y0 * scale + scope_y

        x1 = v[(i[1]) - 1][2]
        y1 = v[(i[1]) - 1][1]
        z1 = -v[(i[1]) - 1][0]

        px1 = x1 * scale + scope_x
        py1 = -y1 * scale + scope_y

        x2 = v[(i[2]) - 1][2]
        y2 = v[(i[2]) - 1][1]
        z2 = -v[(i[2]) - 1][0]

        px2 = x2 * scale + scope_x
        py2 = -y2 * scale + scope_y

        normal = np.cross([x1 - x2, y1 - y2, z1 - z2], [x1 - x0, y1 - y0, z1 - z0])
        l = [0, 0, 1]
        normal_ized = np.dot(normal, l) / (np.linalg.norm(normal) * np.linalg.norm(l))

        color = [(-i * normal_ized) for i in pistachio]

        if normal_ized < 0:
            triangle(px0, py0, z0, px1, py1, z1, px2, py2, z2, color, img_mat, z_buf)

def barocent(x, y, x0, y0, x1, y1, x2, y2):
    lambda0 = ((x - x2) * (y1 - y2) - (x1 - x2) * (y - y2)) / ((x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2))
    lambda1 = ((x0 - x2) * (y - y2) - (x - x2) * (y0 - y2)) / ((x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2))
    lambda2 = 1.0 - lambda0 - lambda1
    return lambda0, lambda1, lambda2


def triangle(x0, y0, z0, x1, y1, z1, x2, y2, z2, color, img_mat, z_buf):
    xmin = floor(min(x0, x1, x2))
    ymin = floor(min(y0, y1, y2))
    xmax = ceil(max(x0, x1, x2))
    ymax = ceil(max(y0, y1, y2))

    if (xmin < 0):
        xmin = 0
    if (ymin < 0):
        ymin = 0
    if (xmax > img_mat.shape[1]):
        xmax = img_mat.shape[1]
    if (ymax > img_mat.shape[0]):
        ymax = img_mat.shape[0]

    for x in range(xmin, xmax + 1):
        for y in range(ymin, ymax + 1):
            lambda0, lambda1, lambda2 = barocent(x, y, x0, y0, x1, y1, x2, y2)
            if (lambda0 >= 0) and (lambda1 >= 0) and (lambda2 >= 0):
                z = lambda0 * z0 + lambda1 * z1 + lambda2 * z2
                if (z < z_buf[y, x]):
                    img_mat[y, x] = color
                    z_buf[y, x] = z

class App:
    def __init__(self, scene, renderer, win_w = 1000, win_h = 1000):
        self.scene = scene
        self.renderer = renderer

        # Оставляем как есть
        # Окно верхнего уровня
        self.root = tk.Tk()
        # Размеры окна
        self.root.geometry(f"{win_w}x{win_h}")
        # Область для рисования внутри окна
        self.canvas = tk.Canvas(self.root, bg='black', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.focus_set()
        # Обновление изображения при изменении размеров окна
        self.canvas.bind('<Configure>', lambda e: self._refit())
        # Привязка обработчика клавиш
        self.root.bind('<Key>', self.on_key)

        # Изображение внутри окна
        self.photo = None
        self.full_image = None

        self.render()

    def on_key(self, event):
        k = event.keysym

        if k == '1':
            self.renderer.scale *= 1.2
        elif k == '2':
            self.renderer.scale /= 1.2
        elif k == 'space':
            Image.fromarray(self.renderer.img_mat).save('cat.png')
            return 'break'
        else:
            return

        self.render()
        # Не обрабатываем дальше – return 'brake'
        return 'break'

    def render(self):
        self.renderer.render(self.scene)
        self.full_image = Image.fromarray(self.renderer.img_mat)
        self._refit()

    # скопировать как есть
    def _refit(self):
        # Если ещё не отрендерилось, пропускаем
        if self.full_image is None: return
        # Ширина и высота области для рисования
        ww = self.canvas.winfo_width()
        wh = self.canvas.winfo_height()
        # Если вдруг сделали область слишком маленькой
        if ww < 10 or wh < 10: return
        # Вписать с сохранением пропорций
        s = min(ww / self.renderer.width, wh / self.renderer.height)
        dw = max(1, int(self.renderer.width * s))
        dh = max(1, int(self.renderer.height * s))
        disp = self.full_image.resize((dw, dh), Image.BILINEAR)
        # Очень важно сохранить ImageTk.PhotoImage(disp) в поле класса
        # Если оно будет локальным, то удалится после выхода сборщиком мусора
        self.photo = ImageTk.PhotoImage(disp)
        self.canvas.delete('all')
        self.canvas.create_image(ww // 2, wh // 2, image=self.photo)

    # скопировать как есть
    def run(self):
        self.root.mainloop()

if __name__ == '__main__':
    height = 1000
    width = 1000
    scale = 1.2
    scope_x = 300
    scope_y = 500
    pistachio = [147, 197, 114]
    scene = Scene("cat.obj")
    renderer = Renderer(height, width, 3, scale, scope_x, scope_y, pistachio)
    """
    renderer.render(scene)
    
    img = Image.fromarray(renderer.img_mat)
    img.save('img.png')
    """
    app = App(scene, renderer).run()
