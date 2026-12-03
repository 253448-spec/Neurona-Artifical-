# Ejercicio de respaldo — Validación analítica y computacional

Uso: caso adicional para demostrar el método si el caso base no puede presentarse o si el profesor pide un ejemplo manual pequeño.

## Ejercicio 1

### Datos

$$x=(0,1,2,3)$$

$$y=(1,3,5,7)$$

La relación exacta es:

$$y=2x+1$$

Por ello, el mínimo exacto es:

$$w^*=2,\qquad b^*=1$$

Con esos valores:

$$L(2,1)=0$$

## Función de pérdida

$$L(w,b)=\frac14\sum_{i=1}^{4}(y_i-(wx_i+b))^2$$

Expanda manualmente:

$$L(w,b)=\frac14[(1-b)^2+(3-(w+b))^2+(5-(2w+b))^2+(7-(3w+b))^2]$$

## Punto inicial

$$P_0=(w_0,b_0)=(0,0)$$

Pérdida inicial:

$$L(0,0)=21$$

Confirmación manual:

- Para `(0,0)`, las predicciones son `(0,0,0,0)`.
- Los residuos son `(1,3,5,7)`.
- Sus cuadrados son `1+9+25+49=84`.
- Divididos entre `4`: `84/4=21`.

## Gradiente analítico

De:

$$L(w,b)=\frac14\sum(y_i-wx_i-b)^2$$

se obtiene:

$$\frac{\partial L}{\partial w}
=-\frac12\sum x_i(y_i-wx_i-b)$$

$$\frac{\partial L}{\partial b}
=-\frac12\sum(y_i-wx_i-b)$$

En `(0,0)`:

- `∂L/∂w=-17`.
- `∂L/∂b=-8`.

Gradiente:

$$\nabla L(0,0)=(-17,-8)$$

## Primera iteración

Usa:

$$\alpha=0.05$$

$$w_1=w_0-\alpha\frac{\partial L}{\partial w}$$

$$w_1=0-0.05(-17)=0.85$$

$$b_1=b_0-\alpha\frac{\partial L}{\partial b}$$

$$b_1=0-0.05(-8)=0.4$$

Por tanto:

$$P_1=(0.85,0.4)$$

Pérdida obtenida por el programa:

$$L(0.85,0.4)=7.05875$$

## Segunda iteración

El gradiente en `P1=(0.85,0.4)` es aproximadamente:

$$\nabla L(0.85,0.4)=(-9.85,-4.65)$$

Actualización:

$$w_2=0.85-0.05(-9.85)=1.3425$$

$$b_2=0.4-0.05(-4.65)=0.6325$$

Por tanto:

$$P_2=(1.3425,0.6325)$$

Pérdida obtenida por el programa:

$$L(1.3425,0.6325)=2.37302188$$

Este valor puede variar muy poco si se utiliza una implementación diferente de punto flotante. El valor mostrado corresponde al resultado reproducible del módulo actual.

## Verificación con Python

Comando:

```powershell
cd "C:\Users\Gigan\OneDrive\Documentos\Neurona_Funcional\Neurona-Artifical-"
.\.venv\Scripts\python.exe -c "import numpy as np, calculo_vectorial as cv; x=np.array([0.,1.,2.,3.]); y=np.array([1.,3.,5.,7.]); r=cv.descenso_gradiente(x,y,0.,0.,.05,1e-5,1e-8,10000); print('Puntos:',r['w'],r['b']); print('Perdida:',r['perdida_final']); print('Iteraciones:',r['iteraciones']); print('Motivo:',r['motivo_paro']); print('w_hist:',r['w_hist'][:3]); print('b_hist:',r['b_hist'][:3]); print('L_hist:',r['perdida_hist'][:3])"
```

Resultado esperado:

- `w≈2`.
- `b≈1`.
- pérdida final `7.9809308724805e-17` o muy cercana a cero por tolerancia.
- método: convergencia por tolerancia en `499` iteraciones.
- historia inicial: pérdida `[21.0, 7.05875, 2.37302188]`.
- las primeras posiciones son `(0,0)`, `(0.85,0.4)` y `(1.3425,0.6325)`.

## Comparación de errores

Para el mínimo exacto:

- Error absoluto de `w`: `|w_computacional-2|`.
- Error absoluto de `b`: `|b_computacional-1|`.
- Error absoluto de pérdida: `|L_computacional-0|`.

Si el error relativo de la pérdida es `0/0` porque la pérdida exacta es cero, reporta error absoluto y explica que no se puede dividir entre cero.

## Ejercicio 2 — Derivada direccional pequeña

Usa el mismo conjunto exacto y `P0=(0,0)`.

Gradiente analítico en `P0=(0,0)`:

$$\nabla L(0,0)=(-17,-8)$$

Dirección:

$$v=(1,-1)$$

Normaliza:

$$u=\frac{(1,-1)}{\sqrt2}
=(0.70710678,-0.70710678)$$

Calcula:

$$D_uL=(-17)(0.70710678)+(-8)(-0.70710678)$$

$$D_uL=-6.363961...$$

Por tanto:

- El resultado es negativo.
- Avanzar en `(1,-1)` disminuye localmente la pérdida desde `(0,0)`.

Comprobación:

$$-\|(-17,-8)\|\leq D_uL\leq\|(-17,-8)\|$$

$$-18.788294...\leq-6.363961...\leq18.788294...$$

## Tabla de validación para el respaldo

| Concepto | Analítico | Python | Diferencia |
|---|---:|---:|---:|
| Pérdida inicial | 21 | ejecutar | calcular |
| Gradiente en P0 | (-17,-8) | ejecutar | calcular |
| Iteración 1 w | 0.85 | ejecutar | calcular |
| Iteración 1 b | 0.40 | ejecutar | calcular |
| Iteración 2 w | 1.3425 | ejecutar | calcular |
| Iteración 2 b | 0.6325 | ejecutar | calcular |
| Resultado final w | 2 | ejecutar | calcular |
| Resultado final b | 1 | ejecutar | calcular |
| Pérdida final | 0 | ejecutar | calcular |

No llenes la columna de Python con valores estimados; ejecútala una vez y copia su salida exacta.

## Cómo usarlo en el artículo

Presenta el caso principal con 200 datos y ruido. Luego agrega el ejercicio pequeño como respaldo:

- Demuestra que el método funciona incluso sin ruido.
- Permite hacer todos los cálculos manuales con números pequeños.
- Confirma la pérdida final cero.
- Permite explicar de forma visual por qué `-∇L` aproxima el mínimo.

No sustituyas el caso base con este ejercicio; el caso base es el principal y el pequeño es una comprobación independiente.
