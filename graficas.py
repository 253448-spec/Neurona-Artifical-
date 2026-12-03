"""Generación de las tres figuras del proyecto de cálculo vectorial.

Contrato de integración:
- Un historial es un arreglo de forma (n, 3) con columnas ``w``, ``b`` y ``L``.
- ``funcion_perdida(w, b)`` debe aceptar escalares y arreglos de NumPy. Al recibir
  una malla debe devolver un arreglo de igual forma, nunca un único escalar.
- ``funcion_gradiente(w, b)`` recibe dos escalares y devuelve ``(dL_dw, dL_db)``.
- Los rangos se amplían automáticamente para incluir trayectoria, punto de prueba
  y el extremo visible de ``u``.

Este módulo solamente visualiza resultados; no genera datos ni entrena la neurona.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TypeAlias

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from numpy.typing import ArrayLike, NDArray


Historial: TypeAlias = NDArray[np.float64]
FuncionPerdida: TypeAlias = Callable[[ArrayLike, ArrayLike], ArrayLike]
FuncionGradiente: TypeAlias = Callable[[float, float], ArrayLike]

DIRECTORIO_PROYECTO = Path(__file__).resolve().parent
DIRECTORIO_FIGURAS = DIRECTORIO_PROYECTO / "latex" / "figuras"
RUTA_FIGURA_1 = DIRECTORIO_FIGURAS / "figura_1_superficie_3d.png"
RUTA_FIGURA_2 = DIRECTORIO_FIGURAS / "figura_2_curvas_nivel.png"
RUTA_FIGURA_3 = DIRECTORIO_FIGURAS / "figura_3_convergencia.png"
DPI_MINIMO = 300


def _validar_dpi(dpi: int) -> None:
    if isinstance(dpi, bool) or not isinstance(dpi, (int, np.integer)):
        raise ValueError("dpi debe ser un número entero mayor o igual que 300.")
    if dpi < DPI_MINIMO:
        raise ValueError("Las figuras deben exportarse al menos a 300 DPI.")


def _validar_historial(historial: ArrayLike, nombre: str = "historial") -> Historial:
    try:
        arreglo = np.asarray(historial, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{nombre} debe contener valores numéricos.") from exc

    if arreglo.ndim != 2 or arreglo.shape[1] != 3 or arreglo.shape[0] == 0:
        raise ValueError(
            f"{nombre} debe tener forma (n, 3), con columnas w, b y L, y n > 0."
        )
    if not np.all(np.isfinite(arreglo)):
        raise ValueError(f"{nombre} contiene valores no finitos (NaN o infinito).")
    return arreglo


def _validar_rango(
    rango: ArrayLike | None, valores: NDArray[np.float64], nombre: str
) -> tuple[float, float]:
    if rango is None:
        minimo = float(np.min(valores))
        maximo = float(np.max(valores))
        margen = max((maximo - minimo) * 0.25, 1.0)
        return minimo - margen, maximo + margen

    try:
        limites = np.asarray(rango, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{nombre} debe ser una tupla (mínimo, máximo).") from exc

    if limites.shape != (2,) or not np.all(np.isfinite(limites)):
        raise ValueError(f"{nombre} debe ser una tupla finita (mínimo, máximo).")
    if limites[0] >= limites[1]:
        raise ValueError(f"El mínimo de {nombre} debe ser menor que el máximo.")
    return float(limites[0]), float(limites[1])


def _incluir_valores_en_rango(
    rango: tuple[float, float], valores: ArrayLike
) -> tuple[float, float]:
    """Amplía un rango cuando sea necesario y deja margen junto a los nuevos extremos."""
    arreglo = np.asarray(valores, dtype=float)
    if arreglo.size == 0 or not np.all(np.isfinite(arreglo)):
        raise ValueError("Los valores utilizados para ajustar los rangos deben ser finitos.")

    minimo = float(np.min(arreglo))
    maximo = float(np.max(arreglo))
    inferior, superior = rango
    margen = max((superior - inferior) * 0.05, 1e-12)
    if minimo <= inferior:
        inferior = minimo - margen
    if maximo >= superior:
        superior = maximo + margen
    return inferior, superior


def _niveles_contorno(perdida: NDArray[np.float64], cantidad: int = 16) -> NDArray[np.float64]:
    """Distribuye niveles cerca del mínimo para no perder sus curvas cerradas."""
    minimo = float(np.min(perdida))
    maximo = float(np.max(perdida))
    amplitud = maximo - minimo
    escala = max(abs(minimo), abs(maximo), 1.0)
    if not np.isfinite(amplitud) or amplitud <= np.finfo(float).eps * escala:
        raise ValueError("La pérdida es casi constante en la malla; no hay contornos útiles.")

    if minimo >= 0.0:
        primer_incremento = max(
            amplitud * 1e-6,
            np.spacing(escala) * 8.0,
        )
        incrementos = np.geomspace(primer_incremento, amplitud, cantidad)
        niveles = minimo + incrementos
    else:
        niveles = np.linspace(minimo, maximo, cantidad)

    return np.unique(niveles[(niveles > minimo) & (niveles <= maximo)])


def _crear_malla(
    rango_w: tuple[float, float], rango_b: tuple[float, float], puntos: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if isinstance(puntos, bool) or not isinstance(puntos, (int, np.integer)) or puntos < 2:
        raise ValueError("La cantidad de puntos de la malla debe ser un entero mayor que 1.")
    valores_w = np.linspace(*rango_w, puntos)
    valores_b = np.linspace(*rango_b, puntos)
    return np.meshgrid(valores_w, valores_b)


def _evaluar_perdida(
    funcion_perdida: FuncionPerdida,
    malla_w: NDArray[np.float64],
    malla_b: NDArray[np.float64],
) -> NDArray[np.float64]:
    try:
        valores = np.asarray(funcion_perdida(malla_w, malla_b), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "funcion_perdida debe aceptar arreglos de NumPy y devolver valores numéricos."
        ) from exc

    if valores.shape != malla_w.shape:
        raise ValueError(
            "funcion_perdida debe devolver un arreglo con la misma forma de la malla "
            "y un valor de pérdida por cada punto; no se acepta un escalar ni broadcasting."
        )
    if not np.all(np.isfinite(valores)):
        raise ValueError("La función de pérdida produjo valores no finitos en la malla.")
    return valores


def _comprobar_perdidas_historial(
    funcion_perdida: FuncionPerdida, historial: Historial
) -> None:
    esperadas = np.asarray(
        funcion_perdida(historial[:, 0], historial[:, 1]), dtype=float
    )
    if esperadas.shape != (historial.shape[0],) or not np.allclose(
        historial[:, 2], esperadas, rtol=1e-6, atol=1e-9
    ):
        raise ValueError(
            "Las pérdidas del historial no coinciden con funcion_perdida(w, b)."
        )


def _guardar_figura(figura: plt.Figure, ruta_salida: str | Path, dpi: int) -> Path:
    ruta = Path(ruta_salida)
    if ruta.suffix.lower() != ".png":
        raise ValueError("La ruta de salida debe tener extensión .png.")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta, dpi=dpi, bbox_inches="tight")
    return ruta


def graficar_superficie_3d(
    funcion_perdida: FuncionPerdida,
    historial: ArrayLike,
    rango_w: ArrayLike | None = None,
    rango_b: ArrayLike | None = None,
    ruta_salida: str | Path = RUTA_FIGURA_1,
    dpi: int = DPI_MINIMO,
    puntos_malla: int = 60,
) -> Path:
    """Exporta la superficie y amplía los rangos para conservar toda la trayectoria."""
    _validar_dpi(dpi)
    datos = _validar_historial(historial)
    _comprobar_perdidas_historial(funcion_perdida, datos)
    limites_w = _validar_rango(rango_w, datos[:, 0], "rango_w")
    limites_b = _validar_rango(rango_b, datos[:, 1], "rango_b")
    limites_w = _incluir_valores_en_rango(limites_w, datos[:, 0])
    limites_b = _incluir_valores_en_rango(limites_b, datos[:, 1])
    malla_w, malla_b = _crear_malla(limites_w, limites_b, puntos_malla)
    malla_perdida = _evaluar_perdida(funcion_perdida, malla_w, malla_b)

    figura = plt.figure(figsize=(11, 8))
    try:
        eje = figura.add_subplot(111, projection="3d")
        superficie = eje.plot_surface(
            malla_w,
            malla_b,
            malla_perdida,
            cmap="viridis",
            alpha=0.58,
            linewidth=0,
            antialiased=True,
        )
        eje.plot(
            datos[:, 0],
            datos[:, 1],
            datos[:, 2],
            color="#111827",
            marker="o",
            markersize=3,
            linewidth=2,
            label="Trayectoria",
        )
        eje.scatter(
            *datos[0],
            color="#16a34a",
            edgecolors="#111827",
            linewidths=1.2,
            s=125,
            depthshade=False,
            label="Punto inicial",
        )
        eje.scatter(
            *datos[-1],
            color="#dc2626",
            edgecolors="#111827",
            linewidths=1.2,
            s=135,
            depthshade=False,
            label="Punto final",
        )
        eje.set(
            title="Superficie de pérdida y trayectoria del descenso del gradiente",
            xlabel="w (pendiente)",
            ylabel="b (sesgo)",
            zlabel="L(w, b)",
        )
        eje.view_init(elev=28, azim=-55)
        eje.legend(loc="upper left")
        figura.colorbar(superficie, ax=eje, shrink=0.65, pad=0.1, label="L(w, b)")
        return _guardar_figura(figura, ruta_salida, dpi)
    finally:
        plt.close(figura)


def graficar_curvas_nivel(
    funcion_perdida: FuncionPerdida,
    funcion_gradiente: FuncionGradiente,
    historial: ArrayLike,
    punto_prueba: ArrayLike,
    vector_u: ArrayLike,
    rango_w: ArrayLike | None = None,
    rango_b: ArrayLike | None = None,
    ruta_salida: str | Path = RUTA_FIGURA_2,
    dpi: int = DPI_MINIMO,
    puntos_malla: int = 160,
    densidad_gradiente: int = 12,
) -> Path:
    """Exporta curvas sin recortar trayectoria, punto de prueba ni el extremo de u."""
    _validar_dpi(dpi)
    datos = _validar_historial(historial)
    _comprobar_perdidas_historial(funcion_perdida, datos)
    limites_w = _validar_rango(rango_w, datos[:, 0], "rango_w")
    limites_b = _validar_rango(rango_b, datos[:, 1], "rango_b")
    limites_w = _incluir_valores_en_rango(limites_w, datos[:, 0])
    limites_b = _incluir_valores_en_rango(limites_b, datos[:, 1])

    punto = np.asarray(punto_prueba, dtype=float)
    direccion = np.asarray(vector_u, dtype=float)
    if punto.shape != (2,) or not np.all(np.isfinite(punto)):
        raise ValueError("punto_prueba debe ser un vector finito (w, b).")
    if direccion.shape != (2,) or not np.all(np.isfinite(direccion)):
        raise ValueError("vector_u debe ser un vector finito de dos componentes.")
    if not np.isclose(np.linalg.norm(direccion), 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError("vector_u debe estar normalizado: su norma debe ser uno.")

    limites_w = _incluir_valores_en_rango(limites_w, punto[0])
    limites_b = _incluir_valores_en_rango(limites_b, punto[1])
    margen_w = 0.12 * (limites_w[1] - limites_w[0])
    margen_b = 0.12 * (limites_b[1] - limites_b[0])
    limites_w = (limites_w[0] - margen_w, limites_w[1] + margen_w)
    limites_b = (limites_b[0] - margen_b, limites_b[1] + margen_b)

    # Graficamos b en una escala lineal normalizada para conservar ángulos y
    # perpendicularidad sin convertir la figura en una franja excesivamente alta.
    escala_b = (limites_w[1] - limites_w[0]) / (limites_b[1] - limites_b[0])
    if not np.isfinite(escala_b) or escala_b <= 0:
        raise ValueError("No se pudo calcular una escala visual válida para el eje b.")
    limites_b_visual = (limites_b[0] * escala_b, limites_b[1] * escala_b)
    longitud_flecha = 0.07 * min(
        limites_w[1] - limites_w[0],
        limites_b_visual[1] - limites_b_visual[0],
    )
    direccion_visual = np.array([direccion[0], direccion[1] * escala_b])
    direccion_visual /= np.linalg.norm(direccion_visual)
    desplazamiento_u_visual = direccion_visual * longitud_flecha

    malla_w, malla_b = _crear_malla(limites_w, limites_b, puntos_malla)
    malla_perdida = _evaluar_perdida(funcion_perdida, malla_w, malla_b)
    margen_quiver_w = 0.08 * (limites_w[1] - limites_w[0])
    margen_quiver_b = 0.08 * (limites_b[1] - limites_b[0])
    rango_quiver_w = (
        limites_w[0] + margen_quiver_w,
        limites_w[1] - margen_quiver_w,
    )
    rango_quiver_b = (
        limites_b[0] + margen_quiver_b,
        limites_b[1] - margen_quiver_b,
    )
    malla_gw, malla_gb = _crear_malla(
        rango_quiver_w, rango_quiver_b, densidad_gradiente
    )
    gradiente_w = np.empty_like(malla_gw)
    gradiente_b = np.empty_like(malla_gb)
    for indice in np.ndindex(malla_gw.shape):
        gradiente = np.asarray(
            funcion_gradiente(float(malla_gw[indice]), float(malla_gb[indice])),
            dtype=float,
        )
        if gradiente.shape != (2,) or not np.all(np.isfinite(gradiente)):
            raise ValueError(
                "funcion_gradiente debe devolver dos valores finitos: (dL_dw, dL_db)."
            )
        gradiente_w[indice], gradiente_b[indice] = gradiente

    gradiente_b_visual = gradiente_b / escala_b
    normas = np.hypot(gradiente_w, gradiente_b_visual)
    unitario_w = np.divide(
        gradiente_w, normas, out=np.zeros_like(normas), where=normas > 0
    )
    unitario_b_visual = np.divide(
        gradiente_b_visual, normas, out=np.zeros_like(normas), where=normas > 0
    )
    malla_b_visual = malla_b * escala_b
    malla_gb_visual = malla_gb * escala_b
    punto_b_visual = punto[1] * escala_b
    figura, eje = plt.subplots(figsize=(10, 8))
    try:
        curvas = eje.contour(
            malla_w,
            malla_b_visual,
            malla_perdida,
            levels=_niveles_contorno(malla_perdida),
            cmap="viridis",
        )
        eje.quiver(
            malla_gw,
            malla_gb_visual,
            unitario_w * longitud_flecha,
            unitario_b_visual * longitud_flecha,
            angles="xy",
            scale_units="xy",
            scale=1,
            color="#475569",
            alpha=0.75,
            width=0.003,
            label="Gradiente (normal en escala visual de b)",
        )
        eje.plot(
            datos[:, 0],
            datos[:, 1] * escala_b,
            color="#111827",
            marker="o",
            markersize=3,
            linewidth=2,
            label="Trayectoria",
        )
        eje.scatter(
            datos[-1, 0],
            datos[-1, 1] * escala_b,
            color="#dc2626",
            edgecolors="#111827",
            linewidths=0.8,
            s=90,
            label="Punto final",
            zorder=7,
        )
        eje.scatter(
            punto[0],
            punto_b_visual,
            color="#7c3aed",
            marker="D",
            s=70,
            label="Punto de prueba",
            zorder=8,
        )
        eje.quiver(
            punto[0],
            punto_b_visual,
            desplazamiento_u_visual[0],
            desplazamiento_u_visual[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color="#dc2626",
            width=0.006,
            label="u (dirección; escala visual ajustada)",
            zorder=9,
        )
        eje.scatter(
            datos[0, 0],
            datos[0, 1] * escala_b,
            facecolors="none",
            edgecolors="#16a34a",
            linewidths=2.5,
            s=190,
            label="Punto inicial",
            zorder=10,
        )
        eje.set(
            title="Curvas de nivel, gradiente y dirección de prueba",
            xlabel="w (pendiente)",
            ylabel="b (sesgo; ticks en unidades originales)",
            xlim=limites_w,
            ylim=limites_b_visual,
        )
        eje.yaxis.set_major_formatter(
            FuncFormatter(lambda valor, _: f"{valor / escala_b:.3g}")
        )
        eje.set_aspect("equal", adjustable="box")
        eje.grid(alpha=0.2)
        eje.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.13),
            fontsize=9,
            ncol=2,
        )
        indices_colorbar = np.linspace(
            0, len(curvas.levels) - 1, min(6, len(curvas.levels)), dtype=int
        )
        colorbar = figura.colorbar(
            curvas,
            ax=eje,
            ticks=curvas.levels[indices_colorbar],
            label="L(w, b)",
        )
        colorbar.ax.yaxis.set_major_formatter(
            FuncFormatter(lambda valor, _: f"{valor:.3g}")
        )
        return _guardar_figura(figura, ruta_salida, dpi)
    finally:
        plt.close(figura)


def graficar_convergencia(
    historiales_por_alpha: Mapping[float, ArrayLike],
    ruta_salida: str | Path = RUTA_FIGURA_3,
    dpi: int = DPI_MINIMO,
    escala_logaritmica: bool = False,
) -> Path:
    """Compara la pérdida por iteración para dos o más tasas de aprendizaje."""
    _validar_dpi(dpi)
    if not isinstance(escala_logaritmica, (bool, np.bool_)):
        raise ValueError("escala_logaritmica debe ser un booleano.")
    if not isinstance(historiales_por_alpha, Mapping) or len(historiales_por_alpha) < 2:
        raise ValueError("Proporciona al menos dos historiales con valores distintos de α.")

    historiales: list[tuple[float, Historial]] = []
    tasas_registradas: set[float] = set()
    punto_inicial: NDArray[np.float64] | None = None
    perdida_inicial: float | None = None
    for alpha, historial in historiales_por_alpha.items():
        try:
            tasa = float(alpha)
        except (TypeError, ValueError) as exc:
            raise ValueError("Cada clave debe ser una tasa α numérica.") from exc
        if not np.isfinite(tasa) or tasa <= 0:
            raise ValueError("Todas las tasas α deben ser finitas y positivas.")
        if tasa in tasas_registradas:
            raise ValueError("Hay tasas α duplicadas después de convertirlas a número.")
        tasas_registradas.add(tasa)

        datos = _validar_historial(historial, f"historial para α={tasa}")
        if punto_inicial is None:
            punto_inicial = datos[0, :2].copy()
            perdida_inicial = float(datos[0, 2])
        else:
            if not np.allclose(datos[0, :2], punto_inicial, rtol=1e-9, atol=1e-12):
                raise ValueError("Las tasas deben compararse desde el mismo punto inicial P₀.")
            if not np.isclose(datos[0, 2], perdida_inicial, rtol=1e-9, atol=1e-12):
                raise ValueError(
                    "Las tasas deben compararse con la misma pérdida inicial L(P₀)."
                )
        if escala_logaritmica and np.any(datos[:, 2] <= 0):
            raise ValueError("La escala logarítmica requiere pérdidas estrictamente positivas.")
        historiales.append((tasa, datos))

    figura, eje = plt.subplots(figsize=(10, 6))
    try:
        for tasa, datos in sorted(historiales, key=lambda elemento: elemento[0]):
            iteraciones = np.arange(datos.shape[0])
            eje.plot(
                iteraciones,
                datos[:, 2],
                marker="o",
                markersize=3,
                markevery=max(1, datos.shape[0] // 12),
                linewidth=2,
                label=f"α = {tasa:g}",
            )
        if escala_logaritmica:
            eje.set_yscale("log")
        etiqueta_perdida = "Pérdida L(w, b)"
        if escala_logaritmica:
            etiqueta_perdida += " (escala logarítmica)"
        eje.set(
            title="Convergencia para distintas tasas de aprendizaje",
            xlabel="Iteración",
            ylabel=etiqueta_perdida,
        )
        eje.grid(True, which="both", alpha=0.25)
        eje.legend()

        cantidad_maxima = max(datos.shape[0] for _, datos in historiales)
        cantidad_minima = min(datos.shape[0] for _, datos in historiales)
        if cantidad_maxima >= 1000 and cantidad_minima <= cantidad_maxima * 0.05:
            # Una divergencia temprana queda comprimida junto al eje Y cuando
            # otra tasa tiene miles de pasos. Este panel muestra ese tramo sin
            # ocultar ni descartar puntos del gráfico principal.
            cantidad_zoom = max(2, min(50, cantidad_minima))
            eje_zoom = eje.inset_axes([0.34, 0.52, 0.36, 0.40])
            for tasa, datos in sorted(historiales, key=lambda elemento: elemento[0]):
                cantidad = min(datos.shape[0], cantidad_zoom)
                eje_zoom.plot(
                    np.arange(cantidad),
                    datos[:cantidad, 2],
                    marker="o",
                    markersize=2,
                    linewidth=1.2,
                    label=f"α = {tasa:g}",
                )
            if escala_logaritmica:
                eje_zoom.set_yscale("log")
            eje_zoom.set_xlim(0, cantidad_zoom - 1)
            eje_zoom.set_title(
                f"Primeras {cantidad_zoom - 1} iteraciones", fontsize=9
            )
            eje_zoom.tick_params(axis="both", labelsize=7)
            eje_zoom.grid(True, which="both", alpha=0.2)

        figura.tight_layout()
        return _guardar_figura(figura, ruta_salida, dpi)
    finally:
        plt.close(figura)


__all__ = [
    "graficar_superficie_3d",
    "graficar_curvas_nivel",
    "graficar_convergencia",
    "RUTA_FIGURA_1",
    "RUTA_FIGURA_2",
    "RUTA_FIGURA_3",
]
