from encodings.punycode import selective_find

import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from math import *
from numba import njit



class Scene:
    def __init__(self, filename, imgname):

        self.v = []
        self.vt = []
        self.f = []
        self.ft = []

        file = open(filename)
        self.texture = np.array(Image.open(imgname))

        for s in file:
            s_spl = s.split()
            if (s_spl[0] == 'v'):
                self.v.append([float(i) for i in s_spl[1:4]])
            elif (s_spl[0] == 'vt'):
                self.vt.append([float(i) for i in s_spl[1:3]])
            elif (s_spl[0] == 'f'):
                self.f.append([int(i.split('/')[0]) for i in s_spl[1:4]])
                self.ft.append([int(i.split('/')[1]) for i in s_spl[1:4]])

        self.v = np.array(self.v)
        self.f = np.array(self.f)
        self.vt = np.array(self.vt)
        self.ft = np.array(self.ft)
        self.vn = np.zeros((self.v.shape[0],3),dtype=np.float32)

        for i in self.f:
            x0 = self.v[(i[0]) - 1][0]
            y0 = self.v[(i[0]) - 1][1]
            z0 = self.v[(i[0]) - 1][2]

            x1 = self.v[(i[1]) - 1][0]
            y1 = self.v[(i[1]) - 1][1]
            z1 = self.v[(i[1]) - 1][2]

            x2 = self.v[(i[2]) - 1][0]
            y2 = self.v[(i[2]) - 1][1]
            z2 = self.v[(i[2]) - 1][2]

            normal = np.cross(np.array([x1 - x2, y1 - y2, z1 - z2]), np.array([x1 - x0, y1 - y0, z1 - z0]))

            self.vn[i[0] - 1] += normal
            self.vn[i[1] - 1] += normal
            self.vn[i[2] - 1] += normal

        for i in range(self.vn.shape[0]):
            self.vn[i] = self.vn[i] / np.linalg.norm(self.vn[i])



class Renderer:
    def __init__(self, height, width, channels, scale, scope_x, scope_y, pistachio):
        self.height = height
        self.width = width
        self.channels = channels
        self.scale = scale
        self.scope_x = scope_x
        self.scope_y = scope_y
        self.pistachio = pistachio

        self.alpha = 0
        self.beta = 3.14/6
        self.gamma = 0
        self.tx = 0
        self.ty = 0
        self.tz = 1000

        self.img_mat = img_mat = np.zeros((self.height, self.width, self.channels), dtype=np.uint8)
        self.z_buf = np.full((self.height, self.width), np.inf, dtype=np.float32)

    def render(self, scene):
        self.img_mat[...] = 0
        self.z_buf[...] = np.inf

        R1 = np.array([[1, 0, 0], [0, cos(self.alpha), sin(self.alpha)], [0, -sin(self.alpha), cos(self.alpha)]])
        R2 = np.array([[cos(self.beta), 0, sin(self.beta)], [0, 1, 0], [-sin(self.beta), 0, cos(self.beta)]])
        R3 = np.array([[cos(self.gamma), sin(self.gamma), 0], [-sin(self.gamma), cos(self.gamma), 0], [0, 0, 1]])
        T1 = np.array([self.tx, self.ty, self.tz])

        new_v = scene.v@(R1@R2@R3).T + T1
        new_vn = scene.vn@(R1@R2@R3).T
        render_model(scene.f, new_v, scene.ft, scene.vt, self.scale, self.scope_x, self.scope_y, self.pistachio, self.img_mat, self.z_buf, new_vn, scene.texture)



@njit(cache=True)
def render_model(f, v, ft, vt, scale, scope_x, scope_y, pistachio, img_mat, z_buf, vn, texture):
    for (i, j) in zip(f, ft):
        x0 = v[i[0] - 1][0]
        y0 = v[i[0] - 1][1]
        z0 = v[i[0] - 1][2]

        px0 = x0/z0 * scale + scope_x
        py0 = -y0/z0 * scale + scope_y

        x1 = v[i[1] - 1][0]
        y1 = v[i[1] - 1][1]
        z1 = v[i[1] - 1][2]

        px1 = (x1/z1)* scale + scope_x
        py1 = -y1/z1 * scale + scope_y

        x2 = v[i[2] - 1][0]
        y2 = v[i[2] - 1][1]
        z2 = v[i[2] - 1][2]

        px2 = x2/z2 * scale + scope_x
        py2 = -y2/z2 * scale + scope_y

        u0 = vt[j[0] - 1][0]
        v0 = vt[j[0] - 1][1]
        u1 = vt[j[1] - 1][0]
        v1 = vt[j[1] - 1][1]
        u2 = vt[j[2] - 1][0]
        v2 = vt[j[2] - 1][1]




        normal = np.cross(np.array([x1 - x2, y1 - y2, z1 - z2]), np.array([x1 - x0, y1 - y0, z1 - z0]))
        l = np.array([0, 0, 1])
        normal_ized = (normal[0] * l[0] + normal[1] * l[1] + normal[2] * l[2]) / (np.sqrt(normal[0]**2 + normal[1]**2 + normal[2]**2) * np.sqrt(l[0]**2 + l[1]**2 + l[2]**2))

        I0 = vn[i[0] - 1][0] * l[0] + vn[i[0] - 1][1] * l[1] + vn[i[0] - 1][2] * l[2]
        I1 = vn[i[1] - 1][0] * l[0] + vn[i[1] - 1][1] * l[1] + vn[i[1] - 1][2] * l[2]
        I2 = vn[i[2] - 1][0] * l[0] + vn[i[2] - 1][1] * l[1] + vn[i[2] - 1][2] * l[2]

        if normal_ized < 0:
            triangle(px0, py0, z0, px1, py1, z1, px2, py2, z2, img_mat, z_buf, I0, I1, I2, u0,v0,u1,v1,u2,v2, texture)


@njit(cache=True)
def barocent(x, y, x0, y0, x1, y1, x2, y2):
    lambda0 = ((x - x2) * (y1 - y2) - (x1 - x2) * (y - y2)) / ((x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2))
    lambda1 = ((x0 - x2) * (y - y2) - (x - x2) * (y0 - y2)) / ((x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2))
    lambda2 = 1.0 - lambda0 - lambda1
    return lambda0, lambda1, lambda2


@njit(cache=True)
def triangle(x0, y0, z0, x1, y1, z1, x2, y2, z2, img_mat, z_buf, I0, I1, I2,u0,v0,u1,v1,u2,v2, texture):

    xmin = floor(min(min(x0, x1), x2))
    ymin = floor(min(min(y0, y1), y2))
    xmax = ceil(max(max(x0, x1), x2))
    ymax = ceil(max(max(y0, y1), y2))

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
                I = I0 * lambda0 + I1 * lambda1 + I2 * lambda2
                u = int((u0 * lambda0 + u1 * lambda1 + u2 * lambda2) * 1024)
                v = int((v0 * lambda0 + v1 * lambda1 + v2 * lambda2) * 1024)

                #color = [int(-j * I) for j in [147,197,114]]

                if (z < z_buf[y, x]):
                    img_mat[y, x, 0] = texture[1023 - v, u, 0] * (-I)
                    img_mat[y, x, 1] = texture[1023 - v, u, 1] * (-I)
                    img_mat[y, x, 2] = texture[1023 - v, u, 2] * (-I)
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

        if k == '=':
            self.renderer.scale *= 1.2
        elif k == '-':
            self.renderer.scale /= 1.2
        elif k == 'space':
            Image.fromarray(self.renderer.img_mat).save('cat.png')
            return 'break'
        elif k == "b":
            self.renderer.beta += 3.14 / 6  #повороты по оси как глобус
        elif k == "n":
            self.renderer.beta -= 3.14 / 6
        elif k == "a":
            self.renderer.alpha += 3.14 / 6  #по тарелке
        elif k == "s":
            self.renderer.alpha -= 3.14 / 6
        elif k == "g":
            self.renderer.gamma += 3.14 / 6  #бой
        elif k == "h":
            self.renderer.gamma -= 3.14 / 6
        elif k == "Right":
            self.renderer.tx += 10
        elif k == "Left":
            self.renderer.tx -= 10
        elif k == "Up":
            self.renderer.ty += 10
        elif k == "Down":
            self.renderer.ty -= 10
        elif k == "z":
            self.renderer.tz += 10
        elif k == "x":
            self.renderer.tz -= 10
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
    scale = 1000
    scope_x = 300
    scope_y = 500
    pistachio = [147, 197, 114]
    scene = Scene("cat.obj", "cat-atlas.jpg")
    renderer = Renderer(height, width, 3, scale, scope_x, scope_y, pistachio)
    """
    renderer.render(scene)
    
    img = Image.fromarray(renderer.img_mat)
    img.save('img.png')
    """
    app = App(scene, renderer).run()
