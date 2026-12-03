# Guía para Aarón — Validación analítica y documento técnico

[Volver al README](../README.md)

Responsable: Aarón

Esta guía explica cómo terminar la parte del proyecto que exige comparar resultados computacionales con cálculos analíticos resueltos a mano y documentarlos en un artículo técnico. El documento final debe ser explicado y revisado por el equipo, pero Aarón puede preparar el borrador técnico y la estructura ejecutable.

## Qué debe entregar esta parte

No basta con decir que el resultado de Python es parecido al cálculo manual. El artículo debe mostrar:

1. Las funciones analíticas completas.
2. Las derivadas parciales obtenidas a mano.
3. La normalización de la dirección `v` y el cálculo de `D_uL`.
4. Las primeras dos iteraciones manuales.
5. Una tabla variando `h` con derivadas exactas, derivadas numéricas y errores.
6. La comparación con los datos reales producidos por el programa.
7. Los valores finales de `w`, `b`, pérdida e iteraciones.
8. La interpretación de diferencias entre cálculo exacto y numérico.

## Caso base que no debe cambiar

Para que todos los cálculos coincidan:

| Parámetro | Valor |
|---|---:|
| `n` | 200 |
| `w_real` | 0.5 |
| `b_real` | 20.0 |
| `ruido` | 2.0 |
| `semilla` | 42 |
| `x_min` | 0.0 |
| `x_max` | 100.0 |
| `P0` | `(0.0, 0.0)` |
| `v` | `(1.0, 1.0)` |
| `alpha` | `0.0002` |
| `h` | `0.00001` |
| `tolerancia` | `0.001` |
| `MAX_ITER` | `200000` |

No cambies el caso base para producir el primer ejercicio. Los cambios solicitados por el profesor se hacen después, aislando una sola variable.

## Paso 1 — Datos y predicción

Explica en el borrador que el generador usa:

$$y_i=w_{real}x_i+b_{real}+\varepsilon_i$$

Para el caso base:

$$y_i=0.5x_i+20+\varepsilon_i$$

La neurona lineal predice:

$$\hat y_i=wx_i+b$$

Muestra que el objetivo es encontrar `w` y `b` que reduzcan la diferencia entre `y_i` y `ŷ_i`.

## Paso 2 — Plantear el MSE a mano

Usa:

$$L(w,b)=\frac{1}{n}\sum_{i=1}^{n}(y_i-(wx_i+b))^2$$

Para el documento, escribe primero el resultado simbólico y después su interpretación:

- Si las predicciones son cercanas a los datos, la pérdida disminuye.
- El cuadrado hace positivos los errores negativos.
- El promedio evita que cambie el resultado solo por modificar `n`.

El resultado computacional inicial en `P0=(0,0)` debe ser:

$$L(0,0)=2213.27040127$$

Si el equipo obtiene otro número, revisar primero semilla, ruido, número de datos y fórmula MSE. No usar una suma sin dividir entre `n`.

## Paso 3 — Derivadas parciales analíticas

A partir de:

$$L(w,b)=\frac1n\sum_{i=1}^{n}(y_i-wx_i-b)^2$$

Calcula y muestra:

$$\frac{\partial L}{\partial w}
=-\frac{2}{n}\sum_{i=1}^{n}x_i(y_i-wx_i-b)$$

$$\frac{\partial L}{\partial b}
=-\frac{2}{n}\sum_{i=1}^{n}(y_i-wx_i-b)$$

En el caso base:

$$\nabla L(0,0)=(-5231.71407765,-89.45257431)$$

El gradiente numérico, con `h=1e-5`, debe ser compatible:

$$\nabla L(0,0)\approx(-5231.71,-89.45)$$

No presentes solo los valores: explica que el gradiente numérico aproxima las derivadas evaluando `L(w+h,b)` y `L(w-h,b)`.

## Paso 4 — Diferencias finitas centradas

Escribe las dos fórmulas:

$$\frac{\partial L}{\partial w}\approx\frac{L(w+h,b)-L(w-h,b)}{2h}$$

$$\frac{\partial L}{\partial b}\approx\frac{L(w,b+h)-L(w,b-h)}{2h}$$

Explica la diferencia:

- `h` controla la aproximación de una derivada.
- `alpha` controla el paso del algoritmo.
- No son el mismo parámetro.

## Paso 5 — Derivada direccional

Normaliza:

$$v=(1,1)$$

$$u=\frac{v}{\|v\|}
=\frac{(1,1)}{\sqrt2}
=(0.70710678,0.70710678)$$

Calcula:

$$D_uL(0,0)=\nabla L(0,0)\cdot u$$

$$D_uL\approx
(-5231.71407765)(0.70710678)
+(-89.45257431)(0.70710678)
=-3762.63$$

Comprueba:

$$-5232.48\leq-3762.63\leq5232.48$$

Interpretación:

- El resultado negativo significa que la pérdida disminuye en esa dirección.
- El límite superior corresponde al gradiente.
- El límite inferior corresponde a `-∇L`.

## Paso 6 — Primera y segunda iteración

La actualización es:

$$P_{k+1}=P_k-\alpha\nabla L(P_k)$$

Usando `P0=(0,0)` y `alpha=0.0002`:

$$w_1=0-(0.0002)(-5231.71)=1.04634282$$

$$b_1=0-(0.0002)(-89.45257431)=0.01789051$$

$$P_1=(1.04634282,0.01789051)$$

Pérdida obtenida:

$$L(P_1)=277.94683376$$

Segunda iteración:

$$P_2=(0.73958478,0.01510360)$$

$$L(P_2)=111.63074209$$

El documento debe mostrar cómo se calculó cada actualización y no mezclar el gradiente exacto con el aproximado sin señalarlo.

## Paso 7 — Resultado final y mínimo exacto

El programa debe reportar:

- `w=0.5132153280`.
- `b=19.3796446832`.
- pérdida final `3.9832352219511735`.
- iteraciones `93345`.
- motivo: tolerancia.

El mínimo exacto obtenido por mínimos cuadrados ordinarios es aproximadamente:

- `w*=0.5131841833`.
- `b*=19.3816827669`.
- pérdida `L*=3.9832342028`.

Errores absolutos:

$$|w-w^*|\approx3.1144725880\times10^{-5}$$

$$|b-b^*|\approx2.0380837534\times10^{-3}$$

Diferencia de pérdida:

$$|L-L^*|\approx1.0190\times10^{-6}$$

Estos errores deben presentarse como demostración de coincidencia, no como si ambos resultados fueran exactamente iguales.

## Paso 8 — Tabla variando h

Valores exactos en `P0=(0,0)`:

- Derivada exacta respecto a `w`: `-5231.714077650897`.
- Derivada exacta respecto a `b`: `-89.452574312247`.

Para cada `h`:

1. Ejecutar `derivada_parcial_w` o `gradiente`.
2. Registrar derivada numérica.
3. Calcular error absoluto:

$$E_a=|x_{numérico}-x_{exacto}|$$

4. Calcular error relativo:

$$E_r=\frac{|x_{numérico}-x_{exacto}|}{|x_{exacto}|}\times100$$

5. Presentar los valores en una tabla.

Tabla recomendada:

| h | derivada numérica dw | error absoluto dw | error relativo dw | derivada numérica db | error absoluto db | error relativo db |
|---:|---:|---:|---:|---:|---:|---:|
| 1e-2 | usar Python | calcular | calcular | usar Python | calcular | calcular |
| 1e-4 | usar Python | calcular | calcular | usar Python | calcular | calcular |
| 1e-6 | usar Python | calcular | calcular | usar Python | calcular | calcular |
| 1e-8 | usar Python | calcular | calcular | usar Python | calcular | calcular |
| 1e-10 | usar Python | calcular | calcular | usar Python | calcular | calcular |
| 1e-12 | usar Python | calcular | calcular | usar Python | calcular | calcular |

No uses `h=1e-16` o menor en el artículo de la versión actual si el programa ya lo rechaza. Se puede mencionar esa protección como limitación numérica, pero no como resultado válido.

## Paso 9 — Comparación del descenso con OLS

El artículo debe incluir:

- Una solución exacta independiente basada en ecuaciones normales o mínimos cuadrados.
- La solución obtenida por descenso.
- Pérdidas respectivas.
- Errores absolutos.
- Interpretación de convergencia.

Comando independiente para OLS:

```powershell
cd "C:\Users\Gigan\OneDrive\Documentos\Neurona_Funcional\Neurona-Artifical-"
.\.venv\Scripts\python.exe -c "import numpy as np, calculo_vectorial as cv; x,y=cv.generar_datos(200,.5,20.,2.,42); X=np.column_stack((np.ones_like(x),x)); coef=np.linalg.lstsq(X,y,rcond=None)[0]; b_star,w_star=coef[0],coef[1]; print(w_star,b_star,cv.perdida_mse(x,y,w_star,b_star))"
```

Resultado esperado:

```text
w*=0.5131841833
b*=19.3816827669
L*=3.9832342028
```

## Paso 10 — Guía para ejecutar el caso y recoger datos

Desde la raíz:

```powershell
cd "C:\Users\Gigan\OneDrive\Documentos\Neurona_Funcional\Neurona-Artifical-"
py main.py
```

Los datos importantes aparecen en consola:

- Configuración usada.
- Pérdida inicial.
- Gradientes numérico y analítico.
- Dirección normalizada.
- Norma del gradiente.
- Derivada direccional.
- Comprobación del teorema.
- Parámetros finales.
- Iteraciones.
- Motivo de paro.

Para ejecutar pruebas:

```powershell
py -m unittest discover -s tests -v
```

En esta ubicación, si `.venv` está roto por una referencia a otra versión de Python, usa `py main.py`; no borres ni reconstruyas el entorno durante la presentación. Si el `.venv` está operativo, también puede usarse:

```powershell
.\.venv\Scripts\python.exe main.py
```

## Paso 11 — Ejercicio alternativo de respaldo

Si el docente pide un ejemplo distinto sin cambiar los datos principales, deja preparado el caso conocido de las pruebas:

Datos:

```text
x=(0,1,2,3)
y=(1,3,5,7)
P0=(0,0)
alpha=0.05
h=1e-5
```

La relación exacta es `y=2x+1`.

Pérdida inicial:

$$L(0,0)=21$$

Primera iteración:

$$w_1=0.85,\qquad b_1=0.4$$

Segunda iteración:

$$w_2=1.3425,\qquad b_2=0.6325$$

Convergencia:

- `w=2`.
- `b=1`.
- pérdida final `0`.

Este caso es útil como respaldo porque permite validar manualmente todos los pasos con números pequeños.

Comando para ejecutar ese modelo:

```powershell
.\.venv\Scripts\python.exe -c "import numpy as np, calculo_vectorial as cv; x=np.array([0.,1.,2.,3.]); y=np.array([1.,3.,5.,7.]); r=cv.descenso_gradiente(x,y,0.,0.,.05,1e-5,1e-8,10000); print(r['w'],r['b'],r['perdida_final'],r['iteraciones'],r['motivo_paro']); print(r['w_hist'][:3]); print(r['b_hist'][:3]); print(r['perdida_hist'][:3])"
```

Además del caso principal, mantiene preparado `docs/ejercicio_respaldo_validacion.md`. Ese respaldo usa datos exactos sin ruido (`y=2x+1`) y permite validar manualmente las dos primeras iteraciones antes de presentar el caso sintético con 200 datos.

## Tabla de errores que debe presentar Aarón

Para cada magnitud comparada:

| Tipo de diferencia | Fórmula | Qué reportar |
|---|---|---|
| Error absoluto | `|numérico-exacto|` | Siempre puede usarse si ambos valores son finitos |
| Error relativo porcentual | `|numérico-exacto|/|exacto|×100` | Solo si el valor exacto no es cero |
| Pérdida final exacta cero | No hay error relativo válido | Reportar error absoluto y explicar división entre cero |

Ejemplo para el caso principal:

- Error absoluto de `w`: `3.1144725880×10^-5`.
- Error absoluto de `b`: `2.0380837534×10^-3`.
- Error absoluto de pérdida: `1.0190×10^-6`.

Ejemplo para el ejercicio exacto `y=2x+1`:

- `w*=2`, `b*=1`, pérdida exacta `0`.
- El módulo convergió a `w≈2.0000000069`, `b≈0.9999999852` y pérdida `7.9809308724805e-17`.
- Reportar los errores absolutos de `w` y `b`; no afirmar un error relativo de pérdida con denominador cero.

## Paso 12 — Plantilla de texto del artículo

Usa esta estructura:

### Resumen

Describe el problema, método y hallazgo principal.

### Marco teórico

Explica neurona lineal, MSE, gradiente, diferencias finitas y derivada direccional.

### Datos y parámetros

Presenta la semilla, `n`, ruido, `P0`, `v`, `alpha`, `h` y límites.

### Desarrollo analítico

Incluye las fórmulas y las primeras dos iteraciones.

### Validación numérica

Presenta tablas de gradiente, derivada direccional, sensibilidad a `h`, iteraciones y tasas.

### Comparación analítica

Compara MSE manual, OLS exacto y descenso numérico.

### Arquitectura de software

Explica brevemente la responsabilidad de `main.py`, `calculo_vectorial.py` y `graficas.py`.

### Resultados y figuras

Inserta las tres imágenes y interpreta cada eje y trayectoria.

### Discusión

Explica por qué existen diferencias pequeñas y qué significado tienen `h`, `alpha`, convergencia y divergencia.

### Conclusiones

Resume:

- El gradiente coincide con el cálculo analítico.
- El descenso alcanza el mínimo con una pequeña diferencia por tolerancia y redondeo.
- `h` afecta precisión numérica.
- `alpha` controla velocidad y estabilidad.
- El método validado sirve como demostración académica de cálculo vectorial aplicado.

## Lista antes de entregar

- [ ] Las fórmulas usan `n=200` y el divisor correcto.
- [ ] El gradiente exacto está mostrado en `P0=(0,0)`.
- [ ] El vector `v` está normalizado correctamente.
- [ ] Las primeras dos iteraciones coinciden con Python.
- [ ] La tabla de `h` usa valores moderados y errores relativos.
- [ ] El mínimo exacto está separado del resultado por descenso.
- [ ] Se explican diferencias por redondeo y tolerancia.
- [ ] Se comparan al menos dos o tres tasas.
- [ ] Las figuras están referenciadas y descritas.
- [ ] Se indica que el máximo de iteraciones no implica convergencia.
