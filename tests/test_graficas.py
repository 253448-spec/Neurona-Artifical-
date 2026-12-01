"""Pruebas aisladas de graficas.py; nunca escriben en latex/figuras.

Para probar contra una versión externa del módulo de Emmanuel sin integrarla en
la rama, define NEURONA_CALCULO_VECTORIAL con la ruta a su calculo_vectorial.py.
Después de la integración, las pruebas importan perdida_mse normalmente.
"""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
from matplotlib.quiver import Quiver
import numpy as np
from PIL import Image

from graficas import (
    _evaluar_perdida,
    _incluir_valores_en_rango,
    graficar_convergencia,
    graficar_curvas_nivel,
    graficar_superficie_3d,
)


def perdida_cuadratica(w, b):
    return (w - 1.0) ** 2 + 2.0 * (b + 0.5) ** 2


def gradiente_cuadratico(w, b):
    return np.array([2.0 * (w - 1.0), 4.0 * (b + 0.5)])


def historial_cuadratico(alpha=0.2, pasos=12):
    punto = np.array([-2.0, 2.0])
    filas = []
    for _ in range(pasos):
        filas.append([punto[0], punto[1], perdida_cuadratica(*punto)])
        punto = punto - alpha * gradiente_cuadratico(*punto)
    filas.append([punto[0], punto[1], perdida_cuadratica(*punto)])
    return np.asarray(filas)


def perdida_mse_expandida(x, y, w, b):
    """Expande w y b sobre mallas y calcula el promedio sobre observaciones."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w_arr, b_arr = np.broadcast_arrays(
        np.asarray(w, dtype=float), np.asarray(b, dtype=float)
    )
    residuos = y_arr - (
        w_arr[..., np.newaxis] * x_arr + b_arr[..., np.newaxis]
    )
    return np.mean(residuos**2, axis=-1)


def cargar_perdida_mse_emmanuel():
    ruta_externa = os.environ.get("NEURONA_CALCULO_VECTORIAL")
    if ruta_externa is None:
        from calculo_vectorial import perdida_mse

        return perdida_mse

    ruta = Path(ruta_externa).resolve()
    especificacion = importlib.util.spec_from_file_location(
        "calculo_vectorial_emmanuel", ruta
    )
    if especificacion is None or especificacion.loader is None:
        raise ImportError(f"No se pudo cargar el módulo de Emmanuel desde {ruta}")
    modulo = importlib.util.module_from_spec(especificacion)
    especificacion.loader.exec_module(modulo)
    return modulo.perdida_mse


class CasoConCarpetaTemporal(unittest.TestCase):
    def setUp(self):
        self.directorio_temporal = tempfile.TemporaryDirectory()
        self.salida = Path(self.directorio_temporal.name)
        self.historial = historial_cuadratico()

    def tearDown(self):
        plt.close("all")
        self.directorio_temporal.cleanup()

    def comprobar_png_300_dpi(self, ruta):
        self.assertTrue(ruta.is_file())
        self.assertGreater(ruta.stat().st_size, 0)
        with Image.open(ruta) as imagen:
            self.assertEqual(imagen.format, "PNG")
            dpi = imagen.info.get("dpi")
            self.assertIsNotNone(dpi)
            self.assertTrue(all(abs(valor - 300.0) < 0.01 for valor in dpi))


class PruebasEvaluacionPerdida(CasoConCarpetaTemporal):
    def test_exige_un_valor_por_celda_y_rechaza_escalar(self):
        malla_w, malla_b = np.meshgrid(np.linspace(-1, 1, 4), np.linspace(-2, 2, 3))
        with self.assertRaisesRegex(ValueError, "no se acepta un escalar"):
            _evaluar_perdida(lambda w, b: 1.0, malla_w, malla_b)

    def test_rechaza_broadcasting_con_forma_parcial(self):
        malla_w, malla_b = np.meshgrid(np.linspace(-1, 1, 4), np.linspace(-2, 2, 3))
        with self.assertRaisesRegex(ValueError, "misma forma"):
            _evaluar_perdida(lambda w, b: np.ones((1, 4)), malla_w, malla_b)

    def test_conserva_valores_y_forma_cuando_son_correctos(self):
        malla_w, malla_b = np.meshgrid(np.linspace(-1, 1, 4), np.linspace(-2, 2, 3))
        resultado = _evaluar_perdida(perdida_cuadratica, malla_w, malla_b)
        self.assertEqual(resultado.shape, (3, 4))
        np.testing.assert_allclose(resultado, perdida_cuadratica(malla_w, malla_b))


class PruebasMSEExpandido(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.perdida_emmanuel = staticmethod(cargar_perdida_mse_emmanuel())
        except (ImportError, AttributeError, FileNotFoundError) as error:
            raise unittest.SkipTest(
                "Integra calculo_vectorial.py o define NEURONA_CALCULO_VECTORIAL"
            ) from error

    def test_malla_9x9_con_7_y_9_observaciones(self):
        malla_w, malla_b = np.meshgrid(
            np.linspace(-0.8, 1.4, 9), np.linspace(-1.5, 2.0, 9)
        )
        for cantidad in (7, 9):
            with self.subTest(observaciones=cantidad):
                x = np.linspace(0.2, 1.4, cantidad)
                y = 0.7 * x - 0.2 + np.linspace(-0.03, 0.03, cantidad)

                resultado = _evaluar_perdida(
                    lambda w, b: perdida_mse_expandida(x, y, w, b), malla_w, malla_b
                )
                esperado = np.empty((9, 9))
                for indice in np.ndindex((9, 9)):
                    esperado[indice] = self.perdida_emmanuel(
                        x, y, float(malla_w[indice]), float(malla_b[indice])
                    )

                self.assertEqual(resultado.shape, (9, 9))
                self.assertEqual(esperado.shape, (9, 9))
                np.testing.assert_allclose(resultado, esperado, rtol=1e-12, atol=1e-12)

                w = 0.35
                b = -0.4
                residuos = y - (w * x + b)
                promedio_observaciones = np.sum(residuos**2) / cantidad
                self.assertAlmostEqual(
                    float(perdida_mse_expandida(x, y, w, b)),
                    float(promedio_observaciones),
                    places=12,
                )


class PruebasRangos(CasoConCarpetaTemporal):
    def test_amplia_rangos_y_conserva_los_que_ya_son_suficientes(self):
        ampliado = _incluir_valores_en_rango((-1.0, 1.0), [-3.0, 0.2, 2.0])
        self.assertLess(ampliado[0], -3.0)
        self.assertGreater(ampliado[1], 2.0)
        self.assertEqual(
            _incluir_valores_en_rango((-1.0, 1.0), [-0.5, 0.5]), (-1.0, 1.0)
        )

    def test_superficie_no_recorta_trayectoria_con_rango_estrecho(self):
        ruta = graficar_superficie_3d(
            perdida_cuadratica,
            self.historial,
            rango_w=(-0.5, 0.5),
            rango_b=(-0.5, 0.5),
            ruta_salida=self.salida / "superficie.png",
            puntos_malla=8,
        )
        self.comprobar_png_300_dpi(ruta)

    def test_curvas_incluyen_punto_y_vector_fuera_del_rango_inicial(self):
        ruta = graficar_curvas_nivel(
            perdida_cuadratica,
            gradiente_cuadratico,
            self.historial,
            punto_prueba=(4.0, -4.0),
            vector_u=(1.0, 0.0),
            rango_w=(-0.5, 0.5),
            rango_b=(-0.5, 0.5),
            ruta_salida=self.salida / "curvas.png",
            puntos_malla=12,
            densidad_gradiente=5,
        )
        self.comprobar_png_300_dpi(ruta)

    def test_limites_finales_contienen_trayectoria_punto_y_extremo_u(self):
        captura = {}

        def capturar_limites(figura, ruta_salida, dpi):
            eje = figura.axes[0]
            flechas = [artista for artista in eje.collections if isinstance(artista, Quiver)]
            flecha_u = flechas[-1]
            captura["w"] = eje.get_xlim()
            captura["b"] = eje.get_ylim()
            captura["extremo_u"] = (
                float(flecha_u.X[0] + flecha_u.U[0]),
                float(flecha_u.Y[0] + flecha_u.V[0]),
            )
            return Path(ruta_salida)

        with patch("graficas._guardar_figura", side_effect=capturar_limites):
            graficar_curvas_nivel(
                perdida_cuadratica,
                gradiente_cuadratico,
                self.historial,
                punto_prueba=(4.0, -4.0),
                vector_u=(1.0, 0.0),
                rango_w=(-0.5, 0.5),
                rango_b=(-0.5, 0.5),
                ruta_salida=self.salida / "limites.png",
                puntos_malla=8,
                densidad_gradiente=4,
            )

        valores_w = [*self.historial[:, 0], 4.0, captura["extremo_u"][0]]
        valores_b = [*self.historial[:, 1], -4.0, captura["extremo_u"][1]]
        self.assertLessEqual(captura["w"][0], min(valores_w))
        self.assertGreaterEqual(captura["w"][1], max(valores_w))
        self.assertLessEqual(captura["b"][0], min(valores_b))
        self.assertGreaterEqual(captura["b"][1], max(valores_b))


class PruebasConvergencia(CasoConCarpetaTemporal):
    def test_rechaza_tasas_duplicadas_despues_de_convertir(self):
        with self.assertRaisesRegex(ValueError, "duplicadas"):
            graficar_convergencia(
                {0.1: self.historial, "0.10": self.historial.copy()},
                ruta_salida=self.salida / "duplicadas.png",
            )
        self.assertFalse((self.salida / "duplicadas.png").exists())

    def test_rechaza_perdidas_iniciales_distintas(self):
        otro = self.historial.copy()
        otro[0, 2] += 1.0
        with self.assertRaisesRegex(ValueError, "pérdida inicial"):
            graficar_convergencia(
                {0.1: self.historial, 0.2: otro},
                ruta_salida=self.salida / "perdidas.png",
            )
        self.assertFalse((self.salida / "perdidas.png").exists())

    def test_rechaza_puntos_iniciales_distintos(self):
        otro = self.historial.copy()
        otro[0, 0] += 0.5
        with self.assertRaisesRegex(ValueError, "mismo punto inicial"):
            graficar_convergencia(
                {0.1: self.historial, 0.2: otro},
                ruta_salida=self.salida / "puntos.png",
            )

    def test_exporta_comparacion_valida_en_carpeta_temporal(self):
        ruta = graficar_convergencia(
            {
                0.08: historial_cuadratico(alpha=0.08),
                0.2: historial_cuadratico(alpha=0.2),
            },
            ruta_salida=self.salida / "convergencia.png",
        )
        self.comprobar_png_300_dpi(ruta)
        self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()
