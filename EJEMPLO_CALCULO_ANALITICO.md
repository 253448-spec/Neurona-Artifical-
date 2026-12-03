# Ejemplo completo de cálculo analítico aplicado al proyecto

Documento preparado para transcribir en hojas blancas y explicar durante la exposición.

## Caso elegido

La neurona lineal predice latencia a partir de carga:

$$\hat y_i=wx_i+b$$

Se usó el caso base:

- `n = 200`
- `w_real = 0.5`
- `b_real = 20.0`
- `ruido = 2.0`
- `semilla = 42`
- carga `x` en `[0,100]`
- punto inicial `P0=(w0,b0)=(0,0)`
- dirección de estudio `v=(1,1)`
- tasa `α=0.0002`
- paso finito `h=10^-5`

Los datos sintéticos fueron:

$$y_i=0.5x_i+20+\varepsilon_i$$

El simulador generó `x_i` y `y_i` con semilla fija, por lo que los cálculos siguientes son reproducibles.

## 1. Función de pérdida MSE

$$L(w,b)=\frac1n\sum_{i=1}^{n}(y_i-(wx_i+b))^2$$

La pérdida en el punto inicial fue obtenida por el programa:

$$L(0,0)=2213.27040127$$

Esta pérdida mide el error cuadrático medio antes de entrenar.

## 2. Derivadas parciales analíticas

Como `n=200`, las fórmulas exactas son:

$$\frac{\partial L}{\partial w}
=-\frac{2}{200}\sum_{i=1}^{200}x_i(y_i-wx_i-b)$$

$$\frac{\partial L}{\partial b}
=-\frac{2}{200}\sum_{i=1}^{200}(y_i-wx_i-b)$$

En el punto inicial `(0,0)`, el gradiente analítico obtenido coincide con:

$$\nabla L(0,0)=\left(-5231.71407765,\,-89.45257431\right)$$

El programa obtuvo el gradiente numérico con diferencias finitas centradas:

$$\frac{\partial L}{\partial w}(0,0)
\approx\frac{L(0+h,0)-L(0-h,0)}{2h}$$

$$\frac{\partial L}{\partial b}(0,0)
\approx\frac{L(0,0+h)-L(0,0-h)}{2h}$$

Con `h=10^-5`:

$$\nabla L(0,0)\approx(-5231.71,-89.45)$$

Esto coincide con el gradiente analítico en el punto inicial.

## 3. Derivada direccional

Dirección dada:

$$v=(1,1)$$

La norma es:

$$\|v\|=\sqrt{1^2+1^2}=\sqrt2$$

La dirección unitaria es:

$$u=\frac{v}{\|v\|}
=\left(\frac1{\sqrt2},\frac1{\sqrt2}\right)
=(0.70710678,0.70710678)$$

La derivada direccional es:

$$D_uL(0,0)=\nabla L(0,0)\cdot u$$

$$D_uL
=(-5231.71407765)(0.70710678)
+(-89.45257431)(0.70710678)$$

$$D_uL\approx-3762.63$$

Interpretación:

- El signo es negativo.
- Al avanzar desde `(0,0)` en la dirección `(1,1)`, la pérdida disminuye localmente.

La comprobación del teorema fue:

$$-\|\nabla L\|\leq D_uL\leq\|\nabla L\|$$

La norma del gradiente fue:

$$\|\nabla L\|
=\sqrt{(-5231.71407765)^2+(-89.45257431)^2}
\approx5232.48$$

Por lo tanto:

$$-5232.48\leq-3762.63\leq5232.48$$

La comprobación con 100 direcciones aleatorias cumplió el teorema.

## 4. Primera iteración del descenso del gradiente

La actualización es:

$$P_{k+1}=P_k-\alpha\nabla L(P_k)$$

Con:

- `P0=(0,0)`
- `α=0.0002`
- `∇L(P0)=(-5231.71,-89.45)`

Se calculan las componentes:

$$w_1=w_0-\alpha\frac{\partial L}{\partial w}$$

$$w_1=0-(0.0002)(-5231.71)=1.04634282$$

$$b_1=b_0-\alpha\frac{\partial L}{\partial b}$$

$$b_1=0-(0.0002)(-89.45257431)=0.01789051$$

Primera posición:

$$P_1=(1.04634282,0.01789051)$$

El programa registró la pérdida en ese punto:

$$L(P_1)=277.94683376$$

Esto representa una reducción respecto de:

$$2213.27040127-277.94683376=1935.32356751$$

## 5. Segunda iteración

El programa calculó gradiente y actualización en `P1` y obtuvo:

$$P_2=(0.73958478,0.01510360)$$

$$L(P_2)=111.63074209$$

## 6. Resultado final del entrenamiento

Después de `93,345` iteraciones:

$$w\approx0.5132$$

$$b\approx19.3796$$

La pérdida final fue:

$$L(w,b)=3.98323522$$

La neurona quedó aproximadamente:

$$\hat y=0.5132x+19.3796$$

El mínimo cuadrático exacto obtenido con la muestra completa fue aproximadamente:

$$w^*=0.51318418,\qquad b^*=19.38168277$$

La diferencia respecto al resultado numérico es pequeña:

$$|0.51321533-0.51318418|\approx3.12\times10^{-5}$$

$$|19.37964468-19.38168277|\approx0.00203809$$

Por ello, el descenso del gradiente se acerca correctamente al mínimo.

## 7. Comparación de tasas

Con los mismos datos, `P0` y semilla:

| α | Iteraciones | Resultado |
|---:|---:|---|
| `1e-5` | `20 000` | Llegó a pérdida `79.6318`, sin convergencia dentro del límite |
| `2e-4` | `20 000` | Llegó a pérdida `5.8005`, sin convergencia dentro del límite de comparación |
| `5e-4` | `9` | Divergencia, pérdida aproximadamente `4.029×10^9` |

Debe explicarse que el caso completo con `α=2e-4` sí converge si se permite `200 000` iteraciones, alcanzando convergencia alrededor de `93 345`; la comparación gráfica usa solamente `20 000` iteraciones por diseño.

## 8. Conclusión oral

La derivada direccional y el gradiente permiten decidir la dirección de cambio de la pérdida. El gradiente apunta al crecimiento local, por eso el entrenamiento avanza en `-∇L`. Las diferencias finitas aproximaron correctamente las derivadas. La tasa de aprendizaje controla el tamaño del paso: `α=1e-5` avanza lentamente, `α=2e-4` converge con suficiente precisión y `α=5e-4` hace que la pérdida crezca y diverja.
