"""Pruebas del nucleo matematico de la neurona lineal."""

import unittest

import numpy as np

import calculo_vectorial as cv


class CasoBaseTestCase(unittest.TestCase):
    """Proporciona datos con relacion exacta y = 2*x + 1."""

    def setUp(self):
        self.x = np.array([0.0, 1.0, 2.0, 3.0])
        self.y = np.array([1.0, 3.0, 5.0, 7.0])


class GeneracionDatosTests(CasoBaseTestCase):
    def test_generar_datos_es_reproducible_y_no_modifica_rng_global(self):
        np.random.seed(2026)
        esperado_global = np.random.random(3)
        np.random.seed(2026)

        x1, y1 = cv.generar_datos(20, 1.5, -0.5, 0.1, 123, 0.0, 1.0)
        obtenido_global = np.random.random(3)
        x2, y2 = cv.generar_datos(20, 1.5, -0.5, 0.1, 123, 0.0, 1.0)

        self.assertEqual(x1.shape, (20,))
        self.assertEqual(y1.shape, (20,))
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(y1, y2)
        np.testing.assert_array_equal(obtenido_global, esperado_global)
        self.assertTrue(np.all((x1 >= 0.0) & (x1 <= 1.0)))

    def test_generar_datos_sin_ruido_reproduce_la_recta(self):
        x, y = cv.generar_datos(8, 2.0, 1.0, 0.0, 9, 0.0, 1.0)
        np.testing.assert_allclose(y, 2.0 * x + 1.0, rtol=0.0, atol=1e-15)

    def test_generar_datos_rechaza_parametros_invalidos(self):
        validos = dict(n=5, w_real=2.0, b_real=1.0, ruido=0.1, semilla=7)
        casos = [
            {"n": 0},
            {"n": 2.5},
            {"n": True},
            {"semilla": -1},
            {"semilla": 1.5},
            {"ruido": -0.1},
            {"ruido": np.nan},
            {"w_real": np.inf},
            {"b_real": np.nan},
            {"x_min": 1.0, "x_max": 1.0},
        ]
        for cambios in casos:
            with self.subTest(cambios=cambios):
                parametros = validos | cambios
                with self.assertRaises(ValueError):
                    cv.generar_datos(**parametros)

    def test_predecir_calcula_la_neurona_lineal(self):
        obtenido = cv.predecir(self.x, 2.0, 1.0)
        np.testing.assert_array_equal(obtenido, self.y)


class PerdidaMSETests(CasoBaseTestCase):
    def test_valor_conocido(self):
        self.assertAlmostEqual(cv.perdida_mse(self.x, self.y, 0.5, 2.0), 4.375, places=14)

    def test_acepta_listas_y_detecta_ajuste_perfecto(self):
        self.assertEqual(cv.perdida_mse(self.x.tolist(), self.y.tolist(), 2.0, 1.0), 0.0)

    def test_rechaza_datos_invalidos(self):
        casos = [
            ([], []),
            ([0.0, 1.0], [1.0]),
            ([[0.0, 1.0]], [[1.0, 2.0]]),
            ([0.0, np.nan], [1.0, 2.0]),
            ([0.0, np.inf], [1.0, 2.0]),
            ([0.0, "texto"], [1.0, 2.0]),
        ]
        for x, y in casos:
            with self.subTest(x=x, y=y):
                with self.assertRaises(ValueError):
                    cv.perdida_mse(x, y, 2.0, 1.0)

    def test_rechaza_booleanos_y_tipos_no_numericos(self):
        for w, b in ((True, False), (False, True), ("texto", 1.0), (1.0, "texto")):
            with self.subTest(w=w, b=b):
                with self.assertRaises(ValueError):
                    cv.perdida_mse(self.x, self.y, w, b)

    def test_rechaza_parametros_no_finitos(self):
        for valor in (np.nan, np.inf, -np.inf):
            with self.subTest(w=valor):
                with self.assertRaises(ValueError):
                    cv.perdida_mse(self.x, self.y, valor, 1.0)
            with self.subTest(b=valor):
                with self.assertRaises(ValueError):
                    cv.perdida_mse(self.x, self.y, 2.0, valor)


class PerdidaMSEVectorizadaTests(CasoBaseTestCase):
    def test_escalar_conserva_el_contrato_de_float(self):
        obtenido = cv.perdida_mse_vectorizada(self.x, self.y, 0.5, 2.0)
        self.assertIsInstance(obtenido, float)
        self.assertAlmostEqual(obtenido, 4.375, places=14)

    def test_vectores_coinciden_con_evaluaciones_escalares(self):
        w = np.array([-1.0, 0.5, 2.0, 4.0])
        b = np.array([2.0, 1.0, 0.0, -2.0])
        obtenido = cv.perdida_mse_vectorizada(self.x, self.y, w, b)
        esperado = np.array([
            cv.perdida_mse(self.x, self.y, w_i, b_i)
            for w_i, b_i in zip(w, b)
        ])
        self.assertEqual(obtenido.shape, w.shape)
        np.testing.assert_allclose(obtenido, esperado, rtol=1e-13, atol=1e-13)

    def test_mallas_no_dependen_de_dimensiones_coincidentes(self):
        malla_w, malla_b = np.meshgrid(
            np.linspace(-1.0, 2.0, 9), np.linspace(-2.0, 3.0, 9)
        )
        for n in (7, 9):
            with self.subTest(observaciones=n):
                x = np.linspace(0.0, 1.0, n)
                y = 1.7 * x - 0.4 + np.linspace(-0.03, 0.04, n)
                obtenido = cv.perdida_mse_vectorizada(x, y, malla_w, malla_b)
                esperado = np.empty(malla_w.shape)
                for indice in np.ndindex(malla_w.shape):
                    esperado[indice] = cv.perdida_mse(
                        x, y, float(malla_w[indice]), float(malla_b[indice])
                    )
                self.assertEqual(obtenido.shape, (9, 9))
                np.testing.assert_allclose(obtenido, esperado, rtol=1e-13, atol=1e-13)

    def test_broadcasting_entre_columnas_y_filas(self):
        w = np.linspace(-1.0, 2.0, 9)[:, np.newaxis]
        b = np.linspace(-2.0, 3.0, 9)[np.newaxis, :]
        obtenido = cv.perdida_mse_vectorizada(self.x, self.y, w, b)
        esperado = cv.perdida_mse_vectorizada(
            self.x, self.y, np.broadcast_to(w, (9, 9)), np.broadcast_to(b, (9, 9))
        )
        self.assertEqual(obtenido.shape, (9, 9))
        np.testing.assert_allclose(obtenido, esperado, rtol=0.0, atol=0.0)

    def test_rechaza_formas_vacias_no_finitas_y_no_numericas(self):
        casos = [
            (np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0])),
            (np.array([]), np.array([])),
            (np.array([1.0, np.nan]), 1.0),
            (1.0, np.array([np.inf, 2.0])),
            ("texto", 1.0),
        ]
        for w, b in casos:
            with self.subTest(w=w, b=b):
                with self.assertRaises(ValueError):
                    cv.perdida_mse_vectorizada(self.x, self.y, w, b)


class GradienteTests(CasoBaseTestCase):
    def test_gradiente_conocido_y_parciales(self):
        numerico = cv.gradiente(self.x, self.y, 0.5, 2.0, 1e-5)
        analitico = cv.gradiente_analitico(self.x, self.y, 0.5, 2.0)
        np.testing.assert_allclose(numerico, [-7.5, -2.5], rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(numerico, analitico, rtol=0.0, atol=1e-9)
        self.assertAlmostEqual(
            cv.derivada_parcial_w(self.x, self.y, 0.5, 2.0, 1e-5), numerico[0], places=9
        )
        self.assertAlmostEqual(
            cv.derivada_parcial_b(self.x, self.y, 0.5, 2.0, 1e-5), numerico[1], places=9
        )

    def test_gradiente_coincide_en_varios_puntos(self):
        for w, b in ((0.0, 0.0), (0.5, 2.0), (1.5, 0.5), (2.0, 1.0), (3.0, -2.0)):
            with self.subTest(w=w, b=b):
                numerico = cv.gradiente(self.x, self.y, w, b, 1e-5)
                analitico = cv.gradiente_analitico(self.x, self.y, w, b)
                np.testing.assert_allclose(numerico, analitico, rtol=1e-8, atol=1e-8)

    def test_h_extrema_es_rechazada_en_punto_base(self):
        for h in (1e-16, 1e-18):
            with self.subTest(h=h):
                with self.assertRaisesRegex(ValueError, "demasiado pequeno"):
                    cv.gradiente(self.x, self.y, 1.0, 10.0, h)

    def test_h_invalida_es_rechazada(self):
        funciones = (cv.derivada_parcial_w, cv.derivada_parcial_b, cv.gradiente)
        for funcion in funciones:
            for h in (0.0, -1e-5, np.nan, np.inf):
                with self.subTest(funcion=funcion.__name__, h=h):
                    with self.assertRaises(ValueError):
                        funcion(self.x, self.y, 0.5, 2.0, h)


class DireccionTests(CasoBaseTestCase):
    def test_normalizacion_y_derivada_direccional(self):
        u = cv.normalizar_direccion([3.0, 4.0])
        np.testing.assert_allclose(u, [0.6, 0.8], rtol=0.0, atol=1e-15)
        self.assertAlmostEqual(np.linalg.norm(u), 1.0, places=14)

        resultado = cv.derivada_direccional(self.x, self.y, 0.5, 2.0, 1e-5, [3.0, 4.0])
        gradiente = cv.gradiente(self.x, self.y, 0.5, 2.0, 1e-5)
        np.testing.assert_array_equal(resultado["u"], u)
        np.testing.assert_array_equal(resultado["gradiente"], gradiente)
        self.assertAlmostEqual(resultado["derivada"], float(np.dot(gradiente, u)), places=14)
        self.assertAlmostEqual(
            resultado["norma_gradiente"], float(np.linalg.norm(gradiente)), places=14
        )

    def test_normalizacion_es_estable_para_magnitudes_extremas(self):
        u_grande = cv.normalizar_direccion([1e308, 1e308])
        np.testing.assert_allclose(u_grande, [np.sqrt(0.5), np.sqrt(0.5)], rtol=0.0, atol=1e-15)
        u_pequena = cv.normalizar_direccion([1e-300, 1e-300])
        np.testing.assert_allclose(u_pequena, [np.sqrt(0.5), np.sqrt(0.5)], rtol=0.0, atol=1e-15)
        self.assertAlmostEqual(float(np.linalg.norm(u_grande)), 1.0, places=15)
        self.assertAlmostEqual(float(np.linalg.norm(u_pequena)), 1.0, places=15)

    def test_direcciones_invalidas_son_rechazadas(self):
        casos = (
            [],
            [1.0],
            [1.0, 2.0, 3.0],
            [[1.0, 2.0]],
            [0.0, 0.0],
            [np.nan, 1.0],
            [np.inf, 1.0],
            ["texto", 1.0],
        )
        for direccion in casos:
            with self.subTest(direccion=direccion):
                with self.assertRaises(ValueError):
                    cv.normalizar_direccion(direccion)

    def test_teorema_es_reproducible_en_200_direcciones(self):
        primero = cv.comprobar_teorema(self.x, self.y, 0.5, 2.0, 1e-5, 42, 200)
        segundo = cv.comprobar_teorema(self.x, self.y, 0.5, 2.0, 1e-5, 42, 200)
        self.assertTrue(primero["cumple"])
        self.assertEqual(primero["cantidad"], 200)
        self.assertEqual(len(primero["casos"]), 200)
        self.assertEqual(primero, segundo)
        for caso in primero["casos"]:
            self.assertTrue(caso["cumple"])
            self.assertGreaterEqual(caso["derivada"], caso["limite_inferior"] - 1e-8)
            self.assertLessEqual(caso["derivada"], caso["limite_superior"] + 1e-8)

    def test_comprobar_teorema_valida_sus_parametros(self):
        casos = [
            {"cantidad": 0},
            {"cantidad": 2.5},
            {"semilla": -1},
            {"semilla": 1.5},
            {"tolerancia": -1e-8},
            {"tolerancia": np.nan},
        ]
        for cambios in casos:
            with self.subTest(cambios=cambios):
                parametros = dict(semilla=42, cantidad=10, tolerancia=1e-8) | cambios
                with self.assertRaises(ValueError):
                    cv.comprobar_teorema(self.x, self.y, 0.5, 2.0, 1e-5, **parametros)


class DescensoGradienteTests(CasoBaseTestCase):
    def entrenar(self, **cambios):
        parametros = dict(
            x=self.x,
            y=self.y,
            w_inicial=0.0,
            b_inicial=0.0,
            alpha=0.05,
            h=1e-5,
            tolerancia=1e-8,
            max_iter=10000,
        )
        return cv.descenso_gradiente(**(parametros | cambios))

    def test_primeras_dos_iteraciones_coinciden_con_calculo_manual(self):
        resultado = self.entrenar(max_iter=2, tolerancia=1e-12)
        np.testing.assert_allclose(resultado["w_hist"], [0.0, 0.85, 1.3425], atol=1e-9)
        np.testing.assert_allclose(resultado["b_hist"], [0.0, 0.4, 0.6325], atol=1e-9)
        self.assertEqual(resultado["iteraciones"], 2)
        self.assertEqual(resultado["motivo_paro"], "maximo_iteraciones")

    def test_converge_y_genera_historiales_consistentes(self):
        resultado = self.entrenar()
        self.assertTrue(resultado["convergio"])
        self.assertFalse(resultado["divergio"])
        self.assertEqual(resultado["motivo_paro"], "tolerancia")
        self.assertAlmostEqual(resultado["w"], 2.0, places=6)
        self.assertAlmostEqual(resultado["b"], 1.0, places=6)
        self.assertLess(resultado["perdida_final"], resultado["perdida_inicial"])

        longitud = resultado["iteraciones"] + 1
        self.assertEqual(resultado["w_hist"].shape, (longitud,))
        self.assertEqual(resultado["b_hist"].shape, (longitud,))
        self.assertEqual(resultado["perdida_hist"].shape, (longitud,))
        historial = np.column_stack(
            (resultado["w_hist"], resultado["b_hist"], resultado["perdida_hist"])
        )
        self.assertEqual(historial.shape, (longitud, 3))
        perdidas = cv.perdida_mse_vectorizada(
            self.x, self.y, resultado["w_hist"], resultado["b_hist"]
        )
        np.testing.assert_allclose(perdidas, resultado["perdida_hist"], rtol=1e-13, atol=1e-13)

    def test_optimo_inicial_converge_sin_actualizaciones(self):
        resultado = self.entrenar(w_inicial=2.0, b_inicial=1.0)
        self.assertTrue(resultado["convergio"])
        self.assertEqual(resultado["iteraciones"], 0)
        self.assertEqual(resultado["perdida_hist"].shape, (1,))
        self.assertEqual(resultado["motivo_paro"], "tolerancia")

    def test_maximo_de_iteraciones_no_se_reporta_como_convergencia(self):
        resultado = self.entrenar(max_iter=1, tolerancia=1e-12)
        self.assertFalse(resultado["convergio"])
        self.assertFalse(resultado["divergio"])
        self.assertEqual(resultado["motivo_paro"], "maximo_iteraciones")
        self.assertEqual(resultado["iteraciones"], 1)
        self.assertEqual(resultado["perdida_hist"].shape, (2,))

    def test_tasa_excesiva_se_detecta_como_divergencia(self):
        resultado = self.entrenar(alpha=2.0, tolerancia=1e-12, max_iter=100)
        self.assertTrue(resultado["divergio"])
        self.assertFalse(resultado["convergio"])
        self.assertEqual(resultado["motivo_paro"], "divergencia")
        self.assertGreater(resultado["iteraciones"], 0)
        self.assertEqual(
            resultado["perdida_hist"].shape, (resultado["iteraciones"] + 1,)
        )

    def test_parametros_invalidos_son_rechazados(self):
        casos = [
            {"w_inicial": np.nan},
            {"b_inicial": np.inf},
            {"alpha": 0.0},
            {"alpha": -0.1},
            {"alpha": np.nan},
            {"h": 0.0},
            {"h": -1e-5},
            {"tolerancia": 0.0},
            {"tolerancia": np.inf},
            {"max_iter": 0},
            {"max_iter": 2.5},
            {"max_iter": True},
            {"factor_divergencia": 1.0},
            {"factor_divergencia": np.nan},
        ]
        for cambios in casos:
            with self.subTest(cambios=cambios):
                with self.assertRaises(ValueError):
                    self.entrenar(**cambios)

    def test_comparar_tasas_conserva_el_mismo_punto_inicial(self):
        resultados = cv.comparar_tasas(
            self.x, self.y, 0.0, 0.0, [0.05, 0.1], 1e-5, 1e-12, 2
        )
        self.assertEqual(set(resultados), {"0.05", "0.1"})
        for resultado in resultados.values():
            self.assertEqual(resultado["iteraciones"], 2)
            self.assertEqual(resultado["w_hist"][0], 0.0)
            self.assertEqual(resultado["b_hist"][0], 0.0)
            self.assertEqual(resultado["perdida_hist"][0], 21.0)

    def test_comparar_tasas_rechaza_duplicadas_y_booleanos(self):
        with self.assertRaisesRegex(ValueError, "duplicadas"):
            cv.comparar_tasas(self.x, self.y, 0.0, 0.0, [0.0002, 2e-4], 1e-5, 1e-8, 10)
        with self.assertRaises(ValueError):
            cv.comparar_tasas(self.x, self.y, 0.0, 0.0, [True, 0.1], 1e-5, 1e-8, 10)

    def test_tasa_extrema_no_agrega_candidato_no_finito_al_historial(self):
        resultado = cv.descenso_gradiente(
            self.x, self.y, 0.0, 0.0, 1e150, 1e-5, 1e-8, 100
        )
        self.assertTrue(resultado["divergio"])
        self.assertEqual(resultado["motivo_paro"], "divergencia")
        self.assertTrue(np.all(np.isfinite(resultado["w_hist"])))
        self.assertTrue(np.all(np.isfinite(resultado["b_hist"])))
        self.assertTrue(np.all(np.isfinite(resultado["perdida_hist"])))

    def test_comparar_tasas_rechaza_una_coleccion_vacia(self):
        with self.assertRaises(ValueError):
            cv.comparar_tasas(self.x, self.y, 0.0, 0.0, [], 1e-5, 1e-8, 10)


if __name__ == "__main__":
    unittest.main()
