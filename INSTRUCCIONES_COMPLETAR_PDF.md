# Completar el reporte PDF

## Estado actual

Ya están completos:

- `latex/reporte_final.tex`.
- `latex/bibliografia.bib`.
- Las tres imágenes dentro de `latex/figuras/`.

Falta:

- Instalar una distribución LaTeX.
- Compilar `reporte_final.tex`.
- Revisar el PDF generado.
- Mantener un PDF distinto de cero bytes en `latex/reporte_final.pdf`.

## Opción en Windows: MiKTeX

1. Instala MiKTeX desde la instalación oficial de Windows.
2. Cierra y vuelve a abrir VS Code o la terminal.
3. Comprueba:

```powershell
pdflatex --version
bibtex --version
```

4. Desde la carpeta `latex` ejecuta:

```powershell
cd "C:\Users\Gigan\OneDrive\Documentos\Neurona_Funcional\Neurona-Artifical-\latex"
pdflatex reporte_final.tex
bibtex reporte_final
pdflatex reporte_final.tex
pdflatex reporte_final.tex
```

La segunda ejecución de `pdflatex` sustituye referencias pendientes y la tercera finaliza referencias cruzadas.

## Alternativa: TeX Live

Instala TeX Live y usa los mismos comandos. Si `bibtex` no está disponible, usa `biber` solo si se cambia el estilo bibliográfico; la fuente actual usa `bibtex` con `\bibliography`.

## Revisar antes de entregar

Comprueba:

- El PDF abre correctamente.
- Las tres figuras aparecen.
- Las ecuaciones no muestran errores como `?`, `??` o texto incompleto.
- La tabla de $h$ cabe en el ancho.
- Las referencias bibliográficas aparecen al final.
- No quedan avisos visibles de imágenes no encontradas.
- El tamaño de `reporte_final.pdf` es mayor que cero.

## Comando de verificación

```powershell
Get-Item "C:\Users\Gigan\OneDrive\Documentos\Neurona_Funcional\Neurona-Artifical-\latex\reporte_final.pdf" | Select-Object Name,Length
```

Debe mostrar una longitud mucho mayor que cero.
