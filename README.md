# Estimación de tiempos de viaje en la red formal de Lima

Este proyecto estudia cómo representar una parte de la red formal de transporte de Lima mediante un grafo y cómo estimar tiempos de viaje con modelos de atención sobre grafos. El análisis se centra en el corredor BRT del Metropolitano y las líneas 1 a 9 del Metro incluidas en el escenario de red construido.

El propósito es comparar distintas formas de describir las rutas y sus estaciones, y observar cuáles ofrecen mejores resultados frente a una referencia temporal proyectada. El trabajo es una evaluación metodológica: no es un sistema de información en tiempo real ni valida horarios de operación para pasajeros.

![Red de transporte considerada en el escenario de planificación de Lima y Callao](docs/assets/red-planificada-lima.png)

*Ámbito de red tomado como referencia para el estudio. La red analizada es la representación formal construida para las pruebas.*

## Qué se hizo

El estudio integra la red de Lima como estaciones y conexiones, con atributos asociados a los nodos y las aristas. La representación final contiene 252 nodos y 270 aristas. Sobre ella se compararon dos arquitecturas, GAT y GATv2, para estimar tiempos de viaje.

Para construir una referencia temporal en Lima se emplearon registros observados del metro de Nueva York. Estos registros se convirtieron en tasas de tiempo por distancia y se trasladaron a conexiones de Lima con características comparables. El BRT recibió un ajuste separado y las transferencias se trataron con una regla propia. Por ello, los tiempos resultantes son una **referencia proyectada para el escenario**, no mediciones de la operación limeña.

Las pruebas comparan cuatro configuraciones:

| Prueba | Información incorporada |
| --- | --- |
| P0 | Configuración base de la red |
| P1 | P0 más una etiqueta que describe el tipo de curva de la ruta |
| P2 | P0 más cuatro perfiles de densidad contextual de las estaciones |
| P3 | P1 y P2 combinadas |

Las densidades representan condiciones de día y noche, tanto para días laborables como para feriados. En P2 se incorporan conjuntamente; por tanto, las comparaciones no permiten aislar el efecto de una sola condición.

## Resultados principales

P2 con GAT fue la única de las ocho combinaciones evaluadas que cumplió los tres límites contextuales definidos para comparar predicciones con la referencia proyectada:

| Indicador | P2–GAT | P2–GATv2 | Límite del estudio |
| --- | ---: | ---: | ---: |
| Error porcentual medio (MAPE) | 6.16 % | 8.17 % | Hasta 10 % |
| Percentil 90 del error porcentual | 10.59 % | 12.70 % | Hasta 20 % |
| Recorridos con error de hasta 10 % | 87.3 % | 72.1 % | Al menos 80 % |

Los porcentajes corresponden a 3,521 recorridos completos; las conexiones de transferencia se analizaron por separado. Estos límites son un criterio comparativo definido para este proyecto, no un estándar operativo.

![Comparación de las pruebas frente a los límites contextuales del estudio](docs/assets/criterio-referencia-proyectada.png)

La comparación por longitud también favorece a P2: en los seis intervalos de distancia y para ambas arquitecturas, su MAE fue menor que en P0, P1 y P3. P3 combina densidad y tipo de curva, pero no mejoró el MAE de P2 en esos doce cruces de intervalo y arquitectura.

![Cambios de MAE de P2 frente a P0, P1 y P3 por longitud](docs/assets/comparacion-mae-p2.png)

El desglose de P3 por perfiles de densidad permite examinar las diferencias entre pruebas dentro de grupos de rutas. Esta lectura es descriptiva: las densidades se incorporan en conjunto y están correlacionadas, por lo que no se atribuyen los cambios a una condición específica.

![MAPE de P0 a P3 por perfil y tercil de densidad](docs/assets/p3-mape-densidad.png)

### Contraste con recorridos cronometrados

También se compararon las predicciones guardadas con 11 recorridos cronometrados en el BRT y la Línea 1. En esta muestra, las ocho combinaciones de prueba y arquitectura presentaron un sesgo promedio de sobreestimación. Para P2–GAT, el MAPE fue 59.3 % en BRT y 31.6 % en Línea 1.

![Error por recorrido cronometrado para P2](docs/assets/validacion-cronometrada-p2.png)

Esta muestra es pequeña y no incluye repeticiones ni información completa sobre fecha, hora y condiciones del servicio. El contraste sirve como advertencia sobre la distancia entre la referencia proyectada y los tiempos observados; no constituye una validación general de la operación en Lima.

## Alcance y próximos pasos

El análisis se limita a la red formal representada y a una ejecución de cada configuración. No cubre todos los servicios de Lima y Callao, el transporte informal, la congestión en tiempo real ni las variaciones cotidianas de la operación. Tampoco demuestra que P2–GAT sea la configuración óptima para otras redes o datos.

El hallazgo principal es que, entre las configuraciones probadas, el uso conjunto de densidades contextuales ofreció el resultado más consistente frente a la referencia proyectada. Esto plantea una oportunidad para ampliar el estudio con más observaciones locales, registradas en distintas condiciones de servicio, y con atributos contextuales más precisos. Antes de utilizar las estimaciones para informar tiempos reales o apoyar decisiones de operación, será necesario validarlas con datos representativos de Lima.

## Reproducción de los informes

Instala las dependencias con:

    pip install -r requirements.txt

Los informes de comparación se generan sobre las predicciones guardadas con:

    python run.py --report-validation

Este proceso no vuelve a entrenar los modelos. Requiere los archivos de predicciones P0–P3 y los datos procesados de la red en las ubicaciones esperadas por el proyecto.

Las predicciones generadas y los resultados guardados bajo **src/outputs** no están incluidos en el control de versiones. Por ello, clonar el repositorio no basta para reproducir las cifras y figuras anteriores: primero deben estar disponibles los archivos de entrada correspondientes. Las dependencias generales del proyecto se encuentran en **requirements.txt**.

## Organización del repositorio

- **src/data**: lectura y preparación de la información de las redes.
- **src/main_process**: construcción del grafo de Lima y preparación de los tiempos de referencia.
- **src/routes**: evaluación de modelos y generación de informes.
- **docs/assets**: figuras incluidas en este README.

