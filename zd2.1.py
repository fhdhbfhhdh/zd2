import numpy as np
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt
from typing import List
import numpy.typing as npt


class Probe:
    '''
    Класс для хранения временного сигнала в датчике.
    '''
    def __init__(self, position: int, maxTime: int):
        '''
        position - положение датчика (номер ячейки).
        maxTime - максимальное количество временных
            шагов для хранения в датчике.
        '''
        self.position = position

        # Временные сигналы для полей E и H
        self.E = np.zeros(maxTime)
        self.H = np.zeros(maxTime)

        # Номер временного шага для сохранения полей
        self._time = 0

    def addData(self, E: npt.NDArray, H: npt.NDArray):
        '''
        Добавить данные по полям E и H в датчик.
        '''
        self.E[self._time] = E[self.position]
        self.H[self._time] = H[self.position]
        self._time += 1


class AnimateFieldDisplay:
    '''
    Класс для отображения анимации распространения ЭМ волны в пространстве
    '''

    def __init__(self,
                 maxXSize: int,
                 minYSize: float, maxYSize: float,
                 yLabel: str, d: float,dt: float):
        '''
        maxXSize - размер области моделирования в отсчетах.
        minYSize, maxYSize - интервал отображения графика по оси Y.
        yLabel - метка для оси Y
        '''
        self._maxXSize = maxXSize
        self.d = d
        self.dt = dt
        self._minYSize = minYSize
        self._maxYSize = maxYSize
        self._xdata = None
        self._line = None
        self._xlabel = 'x, м'
        self._ylabel = yLabel
        self._probeStyle = 'xr'
        self._sourceStyle = 'ok'

    def activate(self):
        '''
        Инициализировать окно с анимацией
        '''
        self._xdata = np.arange(self._maxXSize) *self.d

        # Включить интерактивный режим для анимации
        plt.ion()

        # Создание окна для графика
        self._fig, self._ax = plt.subplots()

        # Установка отображаемых интервалов по осям
        self._ax.set_xlim(0, self._maxXSize* self.d)
        self._ax.set_ylim(self._minYSize, self._maxYSize)

        # Установка меток по осям
        self._ax.set_xlabel(self._xlabel)
        self._ax.set_ylabel(self._ylabel)

        # Включить сетку на графике
        self._ax.grid()

        # Отобразить поле в начальный момент времени
        self._line = self._ax.plot(self._xdata, np.zeros(self._maxXSize))[0]

    def drawProbes(self, probesPos: List[int]):
        '''
        Нарисовать датчики.

        probesPos - список координат датчиков для регистрации временных
            сигналов (в отсчетах).
        '''
        probesPos = [pos * self.d for pos in probesPos]
        # Отобразить положение датчиков
        self._ax.plot(probesPos, [0] * len(probesPos), self._probeStyle)

    def drawSources(self, sourcesPos: List[int]):
        '''
        Нарисовать источники.

        sourcesPos - список координат источников (в отсчетах).
        '''
        sourcesPos = [pos * self.d for pos in sourcesPos]
        # Отобразить положение источников
        self._ax.plot(sourcesPos, [0] * len(sourcesPos), self._sourceStyle)

    def drawBoundary(self, position: int):
        '''
        Нарисовать границу в области моделирования.

        position - координата X границы (в отсчетах).
        '''
        position = position * self.d
        self._ax.plot([position, position],
                      [self._minYSize, self._maxYSize],
                      '--k')

    def stop(self):
        '''
        Остановить анимацию
        '''
        plt.ioff()

    def updateData(self, data: npt.NDArray, timeCount: int):
        '''
        Обновить данные с распределением поля в пространстве
        '''
        self._line.set_ydata(data)
        timeCount=timeCount*self.dt
        self._ax.set_title(str(timeCount))
        self._fig.canvas.draw()
        self._fig.canvas.flush_events()

class AnimateFieldDisplayEH:
    '''
    Класс для отображения анимации распространения ЭМ волны в пространстве
    '''

    def __init__(self,
                 maxXSize: int,
                 minYSizeE: float, maxYSizeE: float, d:float,dt:float):
        '''
        maxXSize - размер области моделирования в отсчетах.
        minYSizeE, maxYSizeE - интервал отображения графика по оси Y.
        '''
        Z0 = 120.0 * np.pi
        self._maxXSize = maxXSize
        self.d=d
        self.dt=dt
        self._minYSize_E = minYSizeE
        self._maxYSize_E = maxYSizeE
        self._minYSize_H = minYSizeE / Z0
        self._maxYSize_H = maxYSizeE / Z0
        self._xdata_E = None
        self._xdata_H = None
        self._line_E = None
        self._line_H = None
        self._ax_E = None
        self._ax_H = None
        self._xlabel = 'x, м'
        self._ylabel_E = 'Ez, В/м'
        self._ylabel_H = 'Hy, А/м'
        self._probeStyle = 'xr'
        self._sourceStyle = 'ok'

    def activate(self):
        '''
        Инициализировать окно с анимацией
        '''
        self._xdata_E = np.arange(self._maxXSize)*self.d
        self._xdata_H = np.arange(self._maxXSize)*self.d

        # Включить интерактивный режим для анимации
        plt.ion()

        # Создание окна для графика
        self._fig, (self._ax_E, self._ax_H) = plt.subplots(nrows=2)

        # Установка отображаемых интервалов по осям
        self._ax_E.set_xlim(0, self._maxXSize*self.d)
        self._ax_E.set_ylim(self._minYSize_E, self._maxYSize_E)
        self._ax_H.set_xlim(0, self._maxXSize*self.d)
        self._ax_H.set_ylim(self._minYSize_H, self._maxYSize_H)

        # Установка меток по осям
        self._ax_E.set_xlabel(self._xlabel)
        self._ax_E.set_ylabel(self._ylabel_E)
        self._ax_H.set_xlabel(self._xlabel)
        self._ax_H.set_ylabel(self._ylabel_H)

        # Включить сетку на графике
        self._ax_E.grid()
        self._ax_H.grid()

        # Отобразить поле в начальный момент времени
        self._line_E = self._ax_E.plot(self._xdata_E, np.zeros(self._maxXSize*self.d), '-b')[0]
        self._line_H = self._ax_H.plot(self._xdata_H, np.zeros(self._maxXSize*self.d), '-r')[0]

    def drawProbes(self, probesPos: List[int]):
        '''
        Нарисовать датчики.

        probesPos - список координат датчиков для регистрации временных
            сигналов (в отсчетах).
        '''
        # Отобразить положение датчиков
        self._ax_E.plot(probesPos, [0] * len(probesPos), self._probeStyle)
        self._ax_H.plot(probesPos, [0] * len(probesPos), self._probeStyle)

    def drawSources(self, sourcesPos: List[int]):
        '''
        Нарисовать источники.

        sourcesPos - список координат источников (в отсчетах).
        '''
        # Отобразить положение источников
        self._ax_E.plot(sourcesPos, [0] * len(sourcesPos), self._sourceStyle)
        self._ax_H.plot(sourcesPos, [0] * len(sourcesPos), self._sourceStyle)

    def drawBoundary(self, position: int):
        '''
        Нарисовать границу в области моделирования.

        position - координата X границы (в отсчетах).
        '''
        self._ax_E.plot([position, position],
                      [self._minYSize_E, self._maxYSize_E],
                      '--k')
        self._ax_H.plot([position, position],
                      [self._minYSize_H, self._maxYSize_H],
                      '--k')

    def stop(self):
        '''
        Остановить анимацию
        '''
        plt.ioff()

    def updateData(self, E: npt.NDArray, H: npt.NDArray, timeCount: int):
        '''
        Обновить данные с распределением поля в пространстве
        '''
        self._line_E.set_ydata(E)
        self._line_H.set_ydata(H)
        timeCount=timeCount*self.dt
        self._ax_E.set_title(str(timeCount))
        self._fig.canvas.draw()
        self._fig.canvas.flush_events()

def showProbeSignals(probes: List[Probe], minYSize: float, maxYSize: float, dt: float):
    '''
    Показать графики сигналов, зарегистрированых в датчиках, в секундах.

    probes - список экземпляров класса Probe.
    minYSize, maxYSize - интервал отображения по оси Y.
    dt - шаг по времени (секунды).
    '''
    # Создаем окно и ось
    fig, ax = plt.subplots()

    # Пусть по оси X будет время в секундах
    time_axis = np.arange(len(probes[0].E)) * dt

    # Настройка границ по времени
    ax.set_xlim(0, time_axis[-1])
    ax.set_ylim(minYSize, maxYSize)
    ax.set_xlabel('Время, с')
    ax.set_ylabel('Ez, В/м')
    ax.grid()

    # Построение сигналов
    for probe in probes:
        ax.plot(time_axis, probe.E)

    # Легенды
    legend = ['Probe x = {}'.format(probe.position) for probe in probes]
    ax.legend(legend)

    plt.show()
    
class GaussianDiff:
    ''' Класс с уравнением плоской волны для модулированного гауссова сигнала в дискретном виде
    d - определяет задержку сигнала.
    w - определяет ширину сигнала.
    Nl - количество ячеек на длину волны.
    Sc - число Куранта.
    eps - относительная диэлектрическая проницаемость среды, в которой расположен источник.
    mu - относительная магнитная проницаемость среды, в которой расположен источник.
    '''

    def __init__(self, dt,A, F, Nl, Sc=1.0, eps=1.0, mu=1.0):
        self.A = A
        self.F = F
        self.Nl = Nl
        self.Sc = Sc
        self.eps = eps
        self.mu = mu
        self.dt=dt
        

    def getE(self, m, q):
        '''
        Расчет поля E в дискретной точке пространства m
        в дискретный момент времени q
        '''
        w = 2 * np.sqrt(np.log(self.A)) / (np.pi * self.F)
        d = w * np.sqrt(np.log(self.A))
        return (np.sin(2 * np.pi / self.Nl * (q * self.Sc - m * np.sqrt(self.eps * self.mu))) *
                np.exp(-(((q - m * np.sqrt(self.eps * self.mu) / self.Sc) - d/dt) / (w/dt)) ** 2))

if __name__ == '__main__':

    d = 1e-4
    Z0 = 120.0 * np.pi
    Sc = 1.0
    mu0 = np.pi * 4e-7
    eps0 = 8.854187817e-12
    c = 1.0 / np.sqrt(mu0 * eps0)
    dt = d / c * Sc
    N_l = 2 * int(c / (10e9 * d))
    # Время расчета в отсчетах
    maxTime_sec = 20e-9
    maxTime = int(np.ceil(maxTime_sec / dt))

    # Размер области моделирования в отсчетах
    sizeX_m = 1
    maxSize = int(np.ceil(sizeX_m / d))
    layer_x = 0.6
    layer_x_DX=int(np.ceil(layer_x / d))
    layer_x_2=layer_x+0.03
    layer_x_2_DX=int(np.ceil(layer_x_2 / d))
    layer_x_3=layer_x+0.03+0.03 
    layer_x_3_DX=int(np.ceil(layer_x_3 / d))
    layer_x_4=layer_x+0.03+0.03+0.06
    layer_x_4_DX=int(np.ceil(layer_x_4 / d))
   
    # Положение источника в отсчетах
    sourcePosm = 0.35
    sourcePos = int(np.ceil(sourcePosm / d))
    # Датчики для регистрации поля
    probesPos = [int(np.ceil(0.45 / d)),int(np.ceil(0.25 / d))]
    probes = [Probe(pos, maxTime) for pos in probesPos]
    # Параметры среды
    eps = np.ones(maxSize)
    eps[layer_x_DX:] = 1.1
    eps[layer_x_2_DX:] = 2.5
    eps[layer_x_3_DX:] = 2.5
    eps[layer_x_4_DX:] = 4.5
    mu = np.ones(maxSize-1)
    
    Ez = np.zeros(maxSize)
    Ezspectrumpad = np.zeros(maxTime)
    Ezspectrumotr = np.zeros(maxTime)
    Hy = np.zeros(maxSize - 1)
    
    source = GaussianDiff(dt, 100, 10e9,N_l)

    #Коэффициенты для расчета ABC второй степени
    Sc1Right = Sc / np.sqrt(mu[-1] * eps[-1])
    k1Right = -1 / (1 / Sc1Right + 2 + Sc1Right)
    k2Right = 1 / Sc1Right - 2 + Sc1Right
    k3Right = 2 * (Sc1Right - 1 / Sc1Right)
    k4Right = 4 * (1 / Sc1Right + Sc1Right)
    
    oldEzLeft1 = np.zeros(3)
    oldEzLeft2 = np.zeros(3)
    oldEzRight1 = np.zeros(3)
    oldEzRight2 = np.zeros(3)

    display_field = Ez
    display_ylabel = 'Ez, В/м'
    display_ymin = -1.1
    display_ymax = 1.1
    
    display = AnimateFieldDisplay(maxSize,
                                        display_ymin, display_ymax,
                                        display_ylabel,d,dt)
    display.activate()
    display.drawProbes(probesPos)
    display.drawSources([sourcePos])
    display.drawBoundary(layer_x_DX)
    display.drawBoundary(layer_x_2_DX)
    display.drawBoundary(layer_x_3_DX)
    display.drawBoundary(layer_x_4_DX)

    for q in range(1, maxTime):
        # Расчет компоненты поля H
        Hy[:] = Hy + (Ez[1:] - Ez[:-1]) * Sc / (Z0 * mu)
        # Источник возбуждения с использованием метода TF/SF
        Hy[sourcePos - 1] -= Sc / (Z0 * mu[sourcePos - 1]) * source.getE(0, q)
        # Расчет компоненты поля E
        Ez[1:-1] = Ez[1:-1] + (Hy[1:] - Hy[:-1]) * Sc * Z0 / eps[1:-1]
        # Источник возбуждения с использованием метода TF/SF
        Ez[sourcePos] += (Sc / (np.sqrt(eps[sourcePos] * mu[sourcePos])) *
                          source.getE(-0.5, q + 0.5))
        Sc1Left = Sc / np.sqrt(mu[0] * eps[0])
        k1Left = -1 / (1 / Sc1Left + 2 + Sc1Left)
        k2Left = 1 / Sc1Left - 2 + Sc1Left
        k3Left = 2 * (Sc1Left - 1 / Sc1Left)
        k4Left = 4 * (1 / Sc1Left + Sc1Left)
        # ABC 2 left
        Ez[0] = (k1Left * (k2Left * (Ez[2] + oldEzLeft2[0]) +
                           k3Left * (oldEzLeft1[0] + oldEzLeft1[2] - Ez[1] - oldEzLeft2[1]) -
                           k4Left * oldEzLeft1[1]) - oldEzLeft2[2])
        oldEzLeft2[:] = oldEzLeft1[:]
        oldEzLeft1[:] = Ez[0: 3]
        # ABC 2 right
        Ez[-1] = (k1Right * (k2Right * (Ez[-3] + oldEzRight2[-1]) +
                             k3Right * (oldEzRight1[-1] + oldEzRight1[-3] - Ez[-2] - oldEzRight2[-2]) -
                             k4Right * oldEzRight1[-2]) - oldEzRight2[-3])
        oldEzRight2[:] = oldEzRight1[:]
        oldEzRight1[:] = Ez[-3:]

        for probe in probes:
            probe.addData(Ez, Hy)
            
        if q % 1000 == 0:
            display.updateData(display_field, q)
     
    display.stop()
    showProbeSignals(probes, -1.1, 1.1,dt)
    
    #Спектр
    df = 1/ (maxTime * dt)
    start_index_pad=250*10
    for q in range(1, maxTime):
        Ezspectrumpad[q]=probes[0].E[q]
        Ezspectrumotr[q]=probes[1].E[q]
        print(q)
        
    Ezspectrumpad[start_index_pad:] = [1e-28]
    
    spectrumpad = fft(Ezspectrumpad)
    spectrumotr = fft(Ezspectrumotr)
    koefotr=fftshift(abs(spectrumotr/spectrumpad))
    
    spectrumpad = fftshift(np.abs(fft(Ezspectrumpad)))
    spectrumotr = fftshift(np.abs(fft(Ezspectrumotr)))
    
    freq = np.arange(-maxTime / 2 * df, maxTime / 2 * df, df)
    
    # Отображение спектра
    plt.subplot(1, 1, 1)
    norm_pad = spectrumpad / np.max(spectrumpad)
    norm_otr = spectrumotr / np.max(spectrumpad)      
    plt.plot(freq, norm_pad)
    plt.plot(freq, norm_otr)
    plt.grid()
    plt.xlabel('Частота, Гц')
    plt.ylabel('|S| / |Smax|')
    plt.xlim(0, 10e9)
    
    plt.figure()
    plt.subplot(1, 1, 1)
    plt.plot(freq, koefotr)
    plt.grid()
    plt.ylabel('Г')
    plt.ylim(0, 1)
    plt.xlim(0, 10e9)
    
    plt.show()

