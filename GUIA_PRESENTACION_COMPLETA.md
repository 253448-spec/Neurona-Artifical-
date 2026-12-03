# Guía completa para la presentación del proyecto

Esta guía está escrita para alguien que no programó el proyecto, pero necesita entenderlo, ejecutarlo y defenderlo.

## 1. Idea general en una frase

El proyecto usa una sola neurona lineal para aproximar una relación entre carga de un servidor y latencia. Ajusta dos parámetros, `w` y `b`, siguiendo el vector opuesto al gradiente de una función de error hasta llegar a una combinación con menor pérdida.

No es una red neuronal profunda. Es un modelo matemático sencillo:

$$\hat y=wx+b$$

- `w`: pendiente.
- `b`: intercepto o sesgo.
- `x`: carga del servidor.
- `y`: latencia sintética realista.
- `ŷ`: latencia predicha por el modelo.

## 2. Qué construye el proyecto paso a paso

### Paso 1: generar datos sintéticos

La función `generar_datos` crea 200 cargas `x` entre 0 y 100 y las combina con:

$$y_i=0.5x_i+20+\varepsilon_i$$

- `0.5` es la pendiente real.
- `20` es la latencia base real.
- `ε_i` es ruido aleatorio.
- `semilla=42` hace reproducible el experimento.

### Paso 2: calcular el error

El programa usa error cuadrático medio:

$$L(w,b)=\frac1n\sum_{i=1}^{n}(y_i-(wx_i+b))^2$$

- Los errores negativos se vuelven positivos al elevar al cuadrado.
- Los errores grandes reciben mayor penalización.
- El objetivo es encontrar `w` y `b` que produzcan poca pérdida.

### Paso 3: calcular el gradiente

El programa aproxima las derivadas parciales con diferencias finitas centradas:

$$\frac{\partial L}{\partial w}\approx\frac{L(w+h,b)-L(w-h,b)}{2h}$$

$$\frac{\partial L}{\partial b}\approx\frac{L(w,b+h)-L(w,b-h)}{2h}$$

Juntas forman:

$$\nabla L(w,b)=\left(\frac{\partial L}{\partial w},\frac{\partial L}{\partial b}\right)$$

El gradiente indica la dirección de mayor aumento local de la pérdida.

### Paso 4: mover los parámetros

Como se quiere disminuir la pérdida, se avanza en `-∇L`:

$$P_{k+1}=P_k-\alpha\nabla L(P_k)$$

En componentes:

$$w_{k+1}=w_k-\alpha\frac{\partial L}{\partial w}$$

$$b_{k+1}=b_k-\alpha\frac{\partial L}{\partial b}$$

- `α` es el tamaño del paso.
- `h` sirve para aproximar derivadas; no es el tamaño del paso.

### Paso 5: detener el entrenamiento

El programa puede terminar por:

- Tolerancia: la norma del gradiente ya es suficientemente pequeña.
- Máximo de iteraciones: se alcanzó el límite sin cumplir el criterio.
- Divergencia: la pérdida crece demasiado o deja de ser finita.

Llegar al máximo no significa necesariamente haber convergido.

### Paso 6: producir figuras

La ejecución genera tres PNG:

1. Superficie 3D de la pérdida con trayectoria.
2. Curvas de nivel, gradiente y dirección de prueba.
3. Pérdida por iteración para distintas tasas.

## 3. Qué hace cada archivo

### `main.py`

Es el director principal.

Hace:

- Reúne los parámetros.
- Valida entradas.
- Genera datos.
- Calcula gradientes iniciales.
- Ejecuta el descenso.
- Compara tasas.
- Llama a las funciones gráficas.

No implementa directamente el núcleo matemático; importa funciones de `calculo_vectorial.py` y `graficas.py`.

Bloque principal en `main.py`:

- Líneas de configuración al inicio: datos, `P0`, `V`, `ALPHA`, `H`, tolerancia y máximo de iteraciones.
- `main()`: orden completo de ejecución.
- `if __name__ == "__main__"`: ejecuta `main()` cuando el archivo se abre como programa.

### `calculo_vectorial.py`

Contiene las operaciones matemáticas:

- `generar_datos`
- `predecir`
- `perdida_mse`
- `perdida_mse_vectorizada`
- `derivada_parcial_w`
- `derivada_parcial_b`
- `gradiente`
- `gradiente_analitico`
- `normalizar_direccion`
- `derivada_direccional`
- `comprobar_teorema`
- `descenso_gradiente`
- `comparar_tasas`

Funciones clave:

- `_calcular_mse`: evalúa el MSE.
- `gradiente`: usa diferencias finitas centradas.
- `normalizar_direccion`: convierte `v` en una dirección de longitud uno.
- `descenso_gradiente`: crea los historiales de `w`, `b` y pérdida.

### `graficas.py`

Solo visualiza resultados. No crea datos ni decide el entrenamiento.

Funciones:

- `graficar_superficie_3d`
- `graficar_curvas_nivel`
- `graficar_convergencia`

Exporta automáticamente PNG a 300 DPI en `latex/figuras/`.

### `requirements.txt`

Lista las dependencias:

- NumPy.
- Matplotlib.

No incluye TensorFlow, PyTorch ni bibliotecas de optimización automática.

### `tests/`

Contiene pruebas del núcleo matemático y de las figuras.

Sirven para comprobar:

- MSE.
- Gradientes.
- Derivadas direccionales.
- Historiales.
- Divergencia.
- Formas de arreglos.
- Exportación a 300 DPI.

### `latex/`

Debe contener el reporte y las imágenes finales. En la ubicación funcional hay PNG, pero el `.tex` y `.bib` siguen pendientes en la rama verificada.

## 4. Caso base y resultados que debes memorizar

Caso base:

- `n=200`.
- `w_real=0.5`.
- `b_real=20.0`.
- `ruido=2.0`.
- `semilla=42`.
- `P0=(0,0)`.
- `v=(1,1)`.
- `α=0.0002`.
- `h=10^-5`.
- tolerancia `0.001`.
- máximo `200000`.

Resultados:

- Pérdida inicial: `2213.2704`.
- Gradiente numérico en `P0`: `(-5231.71,-89.45)`.
- Gradiente analítico: igual.
- Norma del gradiente: `5232.48`.
- Dirección unitario: `u=(0.7071,0.7071)`.
- Derivada direccional: `-3762.63`.
- Resultado: `w=0.5132`, `b=19.3796`.
- Pérdida final: `3.98323522`.
- Iteraciones: `93345`.
- Paro: convergencia por tolerancia.

Mínimo aproximado por el modelo:

$$\hat y=0.5132x+19.3796$$

Primeras dos iteraciones:

- Inicio: `(0,0)`, pérdida `2213.2704`.
- Iteración 1: `(1.04634282,0.01789051)`, pérdida `277.94683376`.
- Iteración 2: `(0.73958478,0.01510360)`, pérdida `111.63074209`.

## 5. Derivada direccional: ejemplo oral

Dado:

$$v=(1,1)$$

Primero se normaliza:

$$u=\frac{(1,1)}{\sqrt2}=(0.7071,0.7071)$$

Después:

$$D_uL=\nabla L\cdot u=-3762.63$$

Significado:

- Negativo: la pérdida disminuye al avanzar en esa dirección.
- Positivo: la pérdida aumenta.
- Cero: no hay cambio instantáneo en esa dirección.

Desigualdad comprobada:

$$-5232.48\leq-3762.63\leq5232.48$$

Esto demuestra que no puede superar la tasa máxima de crecimiento en la dirección del gradiente ni ser menor que la tasa máxima de descenso en la dirección contraria.

## 6. Interpretación de las tres figuras

### Figura 1: superficie 3D

- Ejes: `w`, `b`, `L(w,b)`.
- La superficie es el relieve del error.
- Punto verde: punto inicial.
- Punto rojo: punto final.
- Línea negra: trayectoria del descenso.

Explicación:

> El algoritmo comienza con pérdida alta y desciende por el relieve hasta una zona cercana al mínimo.

### Figura 2: curvas de nivel

- Curvas: combinaciones `(w,b)` con la misma pérdida.
- Flechas grises: dirección del gradiente.
- Vector rojo: dirección `u` normalizada.
- Línea negra: trayectoria.
- Punto verde: inicio.
- Punto rojo: final.
- Punto morado: punto de prueba.

Relación importante:

> El gradiente es perpendicular a las curvas de nivel. Por eso `-∇L` cruza aproximadamente las curvas hacia el mínimo.

### Figura 3: convergencia

Eje horizontal:

- Número de iteración.

Eje vertical:

- Pérdida `L(w,b)`.
- Escala logarítmica para mostrar la divergencia sin aplastar las curvas pequeñas.

Tasas:

| α | Resultado a 20 000 iteraciones |
|---:|---|
| `1e-5` | Avanza lentamente, pérdida `79.6318`, sin convergencia en el límite |
| `2e-4` | Avanza adecuadamente, pérdida `5.8005` a 20 000, pero el caso completo llega a tolerancia después de 93 345 |
| `5e-4` | Diverge en 9 iteraciones, pérdida `~4.029×10^9` |

## 7. Diferencia entre `h` y `α`

- `h`: separación usada para aproximar la derivada.
- `α`: tamaño del paso real del descenso.

Usar `h=10^-5` no significa dar pasos de `10^-5`.

El paso real es:

$$P_{k+1}=P_k-\alpha\nabla L(P_k)$$

## 8. Cómo ejecutar el proyecto

Abra terminal en la raíz:

```powershell
cd "C:\Users\Gigan\OneDrive\Documentos\Neurona_Funcional\Neurona-Artifical-"
py main.py
```

No es necesario estar dentro de una rama distinta si los archivos funcionales ya están en esa carpeta.

Para ejecutar pruebas:

```powershell
py -m unittest discover -s tests -v
```

Para comprobar dependencias:

```powershell
py -m pip install -r requirements.txt
```

## 9. Cambios en vivo seguros

Antes de cambiar algo:

1. Conserva semilla, datos y punto inicial.
2. Cambia solo una variable.
3. Vuelve a ejecutar.
4. Observa pérdida, iteraciones y motivo de paro.
5. Explica primero la predicción matemática.

### Cambiar `P0`

Ejemplo seguro:

```python
P0 = (0.5, 10.0)
```

Efecto esperado:

- Los datos no cambian.
- La pérdida inicial cambia.
- El gradiente inicial cambia.
- Puede requerir diferente número de iteraciones.

Prueba ya realizada:

- Pérdida inicial `104.7783`.
- Con máximo `3000`, no convergió.
- Pérdida final `15.9630`.
- Con `α=5e-4` continuó mostrando divergencia.

### Cambiar `V`

Ejemplo:

```python
V = (-1.0, 1.0)
```

Esto modifica solamente el análisis direccional y la flecha visual. La trayectoria de entrenamiento no cambia, porque el descenso usa `-∇L`, no `V`.

Caso nuevo:

- `u=(-0.7071,0.7071)`.
- `D_uL=∇L·u` puede ser distinta.

No puedes usar:

```python
V = (0.0, 0.0)
```

El vector cero no se puede normalizar.

### Cambiar `ALPHA`

Ejemplo seguro:

```python
ALPHA = 1e-5
```

Efecto: pasos pequeños y convergencia lenta.

```python
ALPHA = 5e-4
```

Efecto: puede oscilar o divergir.

No cambies simultáneamente `ALPHAS_COMPARACION` si quieres reproducir exactamente el caso base.

### Cambiar `H`

Ejemplo:

```python
H = 1e-4
```

Para este MSE cuadrático, diferencias centradas siguen siendo precisas. Valores muy pequeños pueden perder precisión por redondeo.

No confundir `H` con `ALPHA`.

### Cambiar máximo de iteraciones

```python
MAX_ITER = 1000
```

Efecto:

- Puede terminar por máximo antes de alcanzar la tolerancia.
- La pérdida final puede ser mayor.
- Debe mostrarse como `máximo de iteraciones`, no como convergencia.

### Cambiar tolerancia

```python
TOLERANCIA = 1e-6
```

Requiere gradiente más pequeño y normalmente más iteraciones.

## 10. Respuestas rápidas a preguntas probables

### ¿Qué problema resuelve?

Relacionar carga con latencia y ajustar una recta que minimice el MSE.

### ¿Por qué se usa MSE?

Porque penaliza errores positivos y negativos de forma cuadrática y tiene derivadas analíticas simples.

### ¿Qué diferencia hay entre predicción y pérdida?

- Predicción: `ŷ=wx+b` para una carga concreta.
- Pérdida: promedio de los errores al cuadrado sobre todos los datos.

### ¿Qué representa el gradiente?

El vector de derivadas parciales. Apunta al mayor crecimiento local de la pérdida.

### ¿Por qué avanzamos en `-∇L`?

Porque queremos disminuir la pérdida y `-∇L` es la dirección de mayor descenso local.

### ¿Qué representa la derivada direccional?

La tasa instantánea de cambio de la pérdida al avanzar en una dirección unitaria concreta.

### ¿Por qué se normaliza `v`?

Para comparar direcciones sin que su longitud altere el valor de la derivada direccional.

### ¿Puede converger el algoritmo a valores reales incorrectos?

Puede aproximarse al mínimo cuadrático de los datos sintéticos, no al modelo real exacto, debido al ruido.

### ¿Qué hace `h` pequeño?

Aumenta el redondeo y puede hacer que las diferencias sean inestables si llega a ser demasiado pequeño.

### ¿Qué hace `α` grande?

Puede producir oscilaciones o divergencia.

### ¿Qué hace `α` pequeña?

Produce pasos cortos y puede requerir muchas iteraciones.

### ¿Por qué se usa una semilla fija?

Para reproducir exactamente el mismo conjunto de datos y las mismas figuras.

### ¿Qué significan los puntos inicial y final en las figuras?

- Inicio: `P0`.
- Final: valores alcanzados al cumplir tolerancia o límite de seguridad.

### ¿Por qué la curva verde se divide verticalmente en Figura 3?

La tasa `5e-4` diverge en 9 iteraciones y el eje horizontal llega a 20 000. El punto se comprime cerca del eje izquierdo.

### ¿Es 300 DPI realmente 300?

Los metadatos muestran `299.9994`, la diferencia proviene del redondeo de metros a píxeles del estándar PNG y equivale a 300 DPI.

## 11. Guion sugerido de exposición

### Inicio — 45 segundos

> Vamos a presentar un simulador numérico de una neurona lineal aplicada a carga y latencia de un servidor. Generaremos datos sintéticos, mediremos su error mediante MSE y ajustaremos los parámetros con descenso del gradiente.

### Modelo — 1 minuto

> La neurona calcula `ŷ=wx+b`. Aquí `w` representa cuánto aumenta la latencia cuando crece la carga y `b` representa la latencia base.

### Matemáticas — 1 minuto

> Usamos MSE para medir el error. El gradiente reúne las derivadas parciales. Como queremos minimizar, avanzamos en `-∇L`. Las derivadas se aproximan con diferencias finitas centradas.

### Resultado — 1 minuto

> Desde `P0=(0,0)` comenzamos con pérdida `2213.2704`. La dirección del gradiente es `(-5231.71,-89.45)`. Después de `93345` iteraciones obtuvimos `w=0.5132`, `b=19.3796` y pérdida `3.9832`.

### Figuras — 1 minuto

Explica una figura por vez:

- Figura 1: trayectoria sobre relieve.
- Figura 2: gradiente perpendicular a curvas de nivel.
- Figura 3: comparación de tasas y divergencia.

### Ejecución — 1 minuto

> A continuación ejecutaremos `py main.py`, mostraremos pérdida inicial y final, motivo de paro y rutas de las tres figuras.

### Cierre — 30 segundos

> El proyecto demuestra cómo los conceptos de derivadas parciales, gradiente y derivada direccional permiten construir un algoritmo real de optimización. La tasa adecuada converge, una tasa pequeña avanza lentamente y una tasa grande puede divergir.

## 12. Rutina de preparación la noche anterior

1. Lleva el ejemplo analítico impreso en hojas blancas.
2. Abre el proyecto en VS Code.
3. Confirma que `main.py` contiene el caso base original.
4. Ejecuta una vez `py main.py`.
5. Confirma que existen los tres PNG.
6. Ejecuta `py -m unittest discover -s tests -v` si hay tiempo.
7. Ten abiertos:
   - `main.py`.
   - `EJEMPLO_CALCULO_ANALITICO.md`.
   - `latex/figuras/figura_1...`.
   - `latex/figuras/figura_2...`.
   - `latex/figuras/figura_3...`.
8. No imprimas solo valores: practica explicar por qué cambian.

## 13. Lista antes de entrar

- [ ] Python abre con `py --version`.
- [ ] `py main.py` funciona.
- [ ] Se restauró `P0=(0,0)`.
- [ ] Se restauró `α=2e-4`.
- [ ] Se restauró `h=10^-5`.
- [ ] Se restauró `MAX_ITER=200000`.
- [ ] La semilla sigue siendo `42`.
- [ ] Las tres figuras existen.
- [ ] Llevo el cálculo físico completo.
- [ ] Sé explicar MSE, gradiente y derivada direccional.
- [ ] Sé explicar las diferencias entre `h` y `α`.
- [ ] Sé explicar por qué se normaliza `v`.
- [ ] Sé explicar convergencia y divergencia.
