# Plan de última noche para presentar mañana

## Objetivo

Salir de la presentación entendiendo el proyecto y pudiendo explicar el caso base, las figuras y tres cambios en vivo sin memorizar código innecesario.

## Bloque 1 — Entender el flujo (20 minutos)

Repite esta explicación hasta decirla sin leer:

> El programa genera datos sintéticos para carga y latencia. Predice con `ŷ=wx+b`. Calcula el MSE. Obtiene el gradiente con diferencias finitas centradas. Avanza en `-∇L` y se detiene por tolerancia, máximo de iteraciones o divergencia. Después genera tres figuras.

Sin mirar código, responde:

1. ¿Qué representan `w` y `b`?
2. ¿Qué mide el MSE?
3. ¿Qué hace el gradiente?
4. ¿Por qué se usa `-∇L`?
5. ¿Qué diferencia hay entre `h` y `α`?

Nota: si el profesor propone un `h` extremadamente pequeño, el programa debe rechazarlo con un mensaje claro en vez de mostrar una convergencia falsa.

Respuestas mínimas:

1. `w` es pendiente; `b` es latencia base o sesgo.
2. Promedio de los cuadrados de los errores.
3. Reúne las derivadas parciales y señala mayor crecimiento local.
4. Para movernos hacia menor pérdida.
5. `h` aproxima derivadas; `α` controla el tamaño del paso real.

## Bloque 2 — Memorizar el caso base (15 minutos)

Datos:

- `n=200`.
- `w_real=0.5`.
- `b_real=20`.
- `ruido=2`.
- `semilla=42`.
- `P0=(0,0)`.
- `v=(1,1)`.
- `α=0.0002`.
- `h=10^-5`.

Resultados:

- Pérdida inicial `2213.2704`.
- Gradiente `(-5231.71,-89.45)`.
- Norma `5232.48`.
- `u=(0.7071,0.7071)`.
- Derivada direccional `-3762.63`.
- Iteraciones `93345`.
- Resultado `w=0.5132`, `b=19.3796`.
- Pérdida final `3.9832`.
- El modelo quedó `ŷ=0.5132x+19.3796`.

## Bloque 3 — Practicar las primeras iteraciones (15 minutos)

Escribe en hoja:

```text
P0=(0,0)
∇L(P0)=(-5231.71,-89.45)
α=0.0002

w1=0-(0.0002)(-5231.71)=1.04634282
b1=0-(0.0002)(-89.45)=0.01789051
P1=(1.04634282,0.01789051)
L(P1)=277.94683376

P2=(0.73958478,0.01510360)
L(P2)=111.63074209
```

Explica verbalmente:

> El gradiente es negativo. Multiplicarlo por `α` y restarlo hace crecer `w` y `b`. La pérdida baja rápidamente de `2213.27` a `277.95` y luego `111.63`.

## Bloque 4 — Saber explicar cada figura (15 minutos)

### Figura 1

> Es la superficie de pérdida. Las coordenadas horizontales son `w` y `b`, y la altura es la pérdida. La trayectoria baja desde una zona de pérdida alta hasta el mínimo.

### Figura 2

> Las curvas son curvas de nivel. Las flechas grises representan el gradiente. El vector rojo representa la dirección normalizada `u`. El gradiente es perpendicular a una curva de nivel. La trayectoria sigue aproximadamente `-∇L`.

### Figura 3

> Compara iteraciones y pérdida para tres tasas. La azul avanza muy despacio, la naranja alcanza casi el mínimo con más eficiencia, y la verde diverge después de pocas iteraciones.

Importante:

- `α=1e-5` tiene pérdida `79.6318` después de 20 000 iteraciones.
- `α=2e-4` tiene pérdida `5.8005` después de 20 000 iteraciones.
- `α=5e-4` diverge en 9 iteraciones.
- La curva de `2e-4` sí converge en el entrenamiento completo de 93 345.

## Bloque 5 — Ensayar cambios de profesor (20 minutos)

Practica únicamente estos tres cambios seguros:

### Cambio seguro 1: P0

Cambia:

```python
P0 = (0.5, 10.0)
```

Predice:

- Pérdida inicial menor: `104.7783`.
- Gradiente distinto.
- Otro número de iteraciones.
- Datos y mínimo no cambian.

Explicación:

> Cambiar `P0` modifica la posición inicial, no la superficie ni los datos. Por eso la trayectoria puede ser distinta incluso cuando el mínimo continúa siendo el mismo.

### Cambio seguro 2: V

Cambia:

```python
V = (-1.0, 1.0)
```

Predice:

- `u=(-0.7071,0.7071)`.
- La derivada direccional puede cambiar de signo o magnitud.
- La trayectoria de entrenamiento no cambia.

Explicación:

> `V` modifica el análisis direccional. El descenso ordinario siempre utiliza `-∇L`.

No ejecutes `V=(0,0)`.

### Cambio seguro 3: ALPHA

Una vez:

```python
ALPHA = 1e-5
```

Predice:

- Pasos pequeños.
- Muchas iteraciones.
- Pérdida disminuye lentamente.

Luego:

```python
ALPHA = 5e-4
```

Predice:

- Pasos grandes.
- Riesgo de oscilación o divergencia.

Después restaura:

```python
ALPHA = 2e-4
P0 = (0.0, 0.0)
V = (1.0, 1.0)
H = 1e-5
MAX_ITER = 200000
TOLERANCIA = 1e-3
```

## Bloque 6 — Rutina exacta de ejecución (10 minutos)

1. Abre terminal.
2. Ejecuta:

```powershell
cd "C:\Users\Gigan\OneDrive\Documentos\Neurona_Funcional\Neurona-Artifical-"
py main.py
```

3. Observa:

- Configuración.
- Gradiente numérico y analítico.
- Derivada direccional.
- Teorema.
- Pérdida inicial/final.
- Iteraciones.
- Motivo de paro.
- Rutas de PNG.

4. Abre las tres figuras.
5. Ejecuta el cambio solicitado si hay tiempo.
6. Explica primero la predicción y después los valores observados.

## Bloque 7 — respuestas de emergencia

Si no sabes qué decir:

- ¿Por qué elegiste MSE?

> Porque mide el error promedio al cuadrado y tiene derivadas fáciles de calcular.

- ¿Por qué el gradiente es negativo?

> Porque en `P0` aumentar `w` o `b` reduce el error.

- ¿Por qué una pequeña tasa converge lentamente?

> Porque cada paso restando `α∇L` es corto.

- ¿Por qué una tasa grande puede divergir?

> Porque puede saltar de un lado a otro del mínimo y aumentar la pérdida.

- ¿Qué ocurre si se alcanza el máximo?

> El programa informa que no concluyó por tolerancia. Puede indicar que necesita más iteraciones o que la tasa no funciona bien.

- ¿Qué pasa si `V=(0,0)`?

> No se puede normalizar ni obtener derivada direccional unitario.

- ¿Qué representa `h`?

> Una separación pequeña para evaluar pérdidas a ambos lados y aproximar una derivada.

- ¿Qué representa `α`?

> La proporción de gradiente que se usa para modificar `w` y `b` en cada iteración.

- ¿Qué diferencia hay entre gradiente y derivada direccional?

> El gradiente es un vector. La derivada direccional es un escalar que mide cambio en una dirección unitaria concreta.

- ¿Por qué el modelo no aprende exactamente `w=0.5` y `b=20`?

> Los datos contienen ruido. El mínimo exacto se ajusta a los datos observados, no necesariamente a los parámetros reales que los generaron.

- ¿Qué significa converger?

> Que la norma del gradiente queda menor que la tolerancia o que los parámetros se acercan al mínimo de forma estable.

## Bloque 8 — checklist 20 minutos antes

- [ ] Tener hojas con el cálculo analítico.
- [ ] Abrir terminal en la carpeta correcta.
- [ ] Confirmar que `P0=(0,0)`.
- [ ] Confirmar `α=2e-4`.
- [ ] Confirmar `h=10^-5`.
- [ ] Confirmar `MAX_ITER=200000`.
- [ ] Confirmar semilla `42`.
- [ ] Ejecutar `py main.py` una vez.
- [ ] Confirmar tres PNG.
- [ ] Tener abierta la guía de presentación.
- [ ] Tener preparada una respuesta para `P0`, `V`, `α` y `h`.
- [ ] Tener preparada la interpretación de las tres figuras.
