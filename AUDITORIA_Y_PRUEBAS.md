# Auditoría y pruebas — proyecto funcional

**Ubicación auditada:** `C:\Users\Gigan\OneDrive\Documentos\Neurona_Funcional\Neurona-Artifical-`

**Rama verificada:** `auditoria-mainprueba1` / `origin/mainprueba1`

**Fecha:** 2 de diciembre de 2026
**Entorno:** Windows, Python 3.15.2, NumPy 2.5.5, Matplotlib 3.11.2

## Resumen

El proyecto integrado de `mainprueba1` funciona y supera las pruebas principales. Se verificaron dos ejecuciones completas del caso base con la misma salida numérica, la generación de las tres figuras y los metadatos PNG a 300 DPI.

## Pruebas ejecutadas

Después de las correcciones del módulo matemático se ejecutaron 50 pruebas: las 45 originales más 5 pruebas específicas de estabilidad y validación. Todas aprobaron.

### Suite unitaria

Comando:

```powershell
py -m unittest discover -s tests -v
```

Resultado:

```text
Ran 40 tests in 2.239s

OK
```

### Ejecución completa

Comando:

```powershell
py main.py
```

Resultado comprobado:

- Datos: `N=200`, `w_real=0.5`, `b_real=20.0`, ruido `2.0`, semilla `42`.
- Punto inicial: `P0=(0,0)`.
- Dirección: `v=(1,1)` normalizada a `u=(0.7071,0.7071)`.
- Gradiente numérico en `P0`: `(-5231.71,-89.45)`.
- Gradiente analítico en `P0`: `(-5231.71,-89.45)`.
- Norma del gradiente: `5232.48`.
- Derivada direccional: `-3762.63`.
- Teorema comprobado con 100 direcciones aleatorias.
- Entrenamiento: `w=0.5132`, `b=19.3796`.
- Pérdida inicial: `2213.2704`.
- Pérdida final: `3.9832`.
- Iteraciones: `93345`.
- Motivo de paro: convergencia por tolerancia.

### Reproducibilidad

Se ejecutó `py main.py` dos veces seguidas con el mismo caso base. Ambos resultados coincidieron en números, iteraciones, motivo de paro y rutas de salida.

### Prueba de cambio de parámetros

Se probó temporalmente, sin conservarlo como caso final:

- `P0=(0.5,10.0)`.
- `MAX_ITER=3000`.
- Comparación con `alpha=[1e-4,2e-4,5e-4]`.

El programa siguió ejecutándose, mostró pérdida inicial `104.7783`, llegó a 3000 iteraciones sin converger y conservó la detección de divergencia para `alpha=5e-4`. Después se restauró exactamente el caso base.

### Figuras y DPI

Se generaron:

- `latex/figuras/figura_1_superficie_3d.png`.
- `latex/figuras/figura_2_curvas_nivel.png`.
- `latex/figuras/figura_3_convergencia.png`.

Metadatos comprobados:

- Figura 1: `2446×1973`, `299.9994×299.9994` DPI.
- Figura 2: `2690×2414`, `299.9994×299.9994` DPI.
- Figura 3: `2970×1770`, `299.9994×299.9994` DPI.

El valor `299.9994` es la conversión estándar de 300 DPI en los metadatos PNG y equivale a 300 DPI.

## Errores o problemas encontrados

### Pendiente final de entrega

1. `latex/reporte_final.tex` contiene el reporte completo y ya no está vacío.
2. `latex/bibliografia.bib` contiene cinco referencias bibliográficas.
3. `latex/reporte_final.pdf` todavía tiene 0 bytes porque no existe en el entorno ningún compilador TeX disponible (`pdflatex`, `xelatex`, `latexmk` o `tectonic`).

El PDF debe compilarse con una distribución como MiKTeX o TeX Live.

Estos son pendientes de documentación, no fallos de ejecución del simulador.

### Observaciones visuales y técnicas

1. La Figura 2 de `mainprueba1` usa `aspect="auto"`, lo que puede deformar visualmente las direcciones si los rangos de `w` y `b` tienen escalas muy distintas.
2. El punto inicial puede quedar tapado por el marcador de punto de prueba cuando ambos están en `(0,0)`.
3. La Figura 2 conserva mallas que pueden tocar el borde y el contorno lineal puede no concentrar suficientes curvas cerca del mínimo. La rama posterior de Carlos contiene mejoras visuales, pero no están integradas aquí.
4. La comparación de tasas usa escala logarítmica, que es apropiada para mostrar la divergencia, pero debe explicarse durante la defensa.
5. `alpha=1e-5` y `alpha=2e-4` alcanzan el máximo de 20 000 iteraciones en la gráfica de comparación; no significa que hayan convergido.
6. `alpha=5e-4` diverge en 9 iteraciones y termina con pérdida aproximadamente `4.029×10^9`; no debe presentarse como una solución.

### Problemas conocidos de validación

1. `normalizar_direccion` usa `np.linalg.norm`; valores muy grandes o muy pequeños pueden producir desbordamiento o subdesbordamiento.
2. `descenso_gradiente` usa `np.sqrt(dw**2+db**2)` y no `np.hypot`; puede perder estabilidad con gradientes extremos.
3. `main.py` no contiene todavía todas las mejoras propuestas para casos límite: booleans, tipos anómalos, `h` extremadamente pequeño y escala logarítmica con pérdida cero.
4. Esta rama no incluye `.gitignore`, así que `.venv/` y cachés podrían agregarse accidentalmente.

## Verificación independiente final del módulo matemático

Se ejecutó nuevamente el módulo con la suite y el caso base real.

- MSE inicial: `2213.2704012681943`.
- Gradiente numérico en `P0`: `-5231.71407763`, `-89.45257437`.
- Gradiente analítico: `-5231.71407765`, `-89.45257431`.
- Derivada direccional para `v=(1,1)`: `-3762.63302345`.
- Resultado de descenso: `w=0.5132153280`, `b=19.3796446832`.
- Pérdida final: `3.9832352219511735`.
- Iteraciones: `93345` por tolerancia.

Se calculó de forma independiente el mínimo de mínimos cuadrados:

- `w* = 0.5131841833`.
- `b* = 19.3816827669`.
- `L(w*,b*) = 3.9832342028`.
- Error absoluto de `w`: `3.1144725880e-05`.
- Error absoluto de `b`: `2.0380837534e-03`.
- Diferencia de pérdida: aproximadamente `1.02e-06`.

Por tanto, el núcleo matemático alcanza correctamente el mínimo de los datos sintéticos. Los errores observados son pequeños y compatibles con el criterio de parada numérico.

### Correcciones verificadas fuera del caso base

- `h=1e-16` o más pequeño se rechaza ahora si no puede representar una perturbación distinta en la escala de `w` y `b`, evitando convergencia falsa.
- La normalización de `v` escala por el componente máximo antes de calcular la norma, evitando overflow y underflow para magnitudes extremas ordinarias.
- `True`, `False`, texto y tipos no convertibles se rechazan con `ValueError` uniforme en las operaciones matemáticas principales.
- El descenso valida candidatos finitos antes de incorporarlos al historial; una tasa excesiva no puede registrar candidatos no finitos.
- `comparar_tasas` rechaza tasas equivalentes o duplicadas y bools antes de entrenar.

Estos cambios no alteran el caso base ni las fórmulas académicas. Sigue siendo recomendable usar valores moderados de `h`, `alpha` y `P0` durante la defensa.

## Estado actual de archivos finales

Además de los documentos de auditoría y cálculo analítico, se generaron los tres PNG definitivos del caso base en `latex/figuras/`. Se conservarán en esta ubicación para revisión del reporte. No se modificó el historial de Git ni se mezclaron ramas durante la auditoría.

## Conclusión

**La ejecución de simulación sí funciona correctamente para el caso base y los cambios normales de defensa.** Los resultados son reproducibles, las pruebas pasan y las tres figuras se exportan a 300 DPI. El contenido LaTeX ya está completo y solo falta compilarlo con una distribución TeX instalada. También conviene integrar las mejoras visuales posteriores de Carlos antes de usar las figuras finales.

## Condiciones para considerar el proyecto listo

- Ejecutar de nuevo `py main.py` desde la raíz después de compilar el reporte.
- Revisar el contenido de `latex/reporte_final.tex` y `latex/bibliografia.bib`.
- Instalar MiKTeX o TeX Live y compilar `reporte_final.pdf`.
- Integrar la corrección visual más reciente de Carlos si existe consenso en el equipo.
- Ensayar cambios solicitados de `P0`, `v`, `alpha` y `h` sin cambiar semilla ni datos para comparar.
