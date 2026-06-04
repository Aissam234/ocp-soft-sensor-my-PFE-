# Calcul Détaillé du Taux de Conversion SO₂ → SO₃

Ce document décrit les étapes et les formules mathématiques utilisées pour calculer le taux de conversion global du dioxyde de soufre (SO₂) en trioxyde de soufre (SO₃) dans le convertisseur, à partir des données brutes du dataset SCADA.

## Objectif

Estimer la performance du convertisseur en calculant la proportion de SO₂ qui est effectivement oxydé en SO₃.

## Données Brutes Originales Pertinentes

*   `Quantite soufre cumulatif m³`: Compteur de volume de soufre liquide (en m³), mis à jour quotidiennement.
*   `Air Nm³/h`: Débit d'air entrant dans le procédé, mesuré en mètres cubes normaux par heure.
*   `Concentration de SO2 dans la tour finale (ppm)`: Concentration de SO₂ mesurée en sortie du procédé (cheminée), en parties par million.
*   `Date`: Date d'enregistrement des données.

## Démarche de Calcul

Les calculs sont effectués chronologiquement, chaque étape utilisant les résultats des étapes précédentes.

### Étape 1 : Calcul du Débit Horaire de Soufre (tonnes/heure)

**But :** Transformer la mesure de volume cumulatif de soufre en un débit massique horaire, qui sera la base du calcul de la production de SO₂.

1.  **Calcul du volume de soufre consommé sur 24h :**
    On calcule la différence de volume entre deux jours consécutifs.
    $$
    \text{Volume\_soufre\_journalier\_m³} = \text{Quantite soufre cumulatif m³ (Jour N)} - \text{Quantite soufre cumulatif m³ (Jour N-1)}
    $$

2.  **Calcul de la masse de soufre consommée sur 24h :**
    On utilise la densité du soufre liquide.
    $$
    \text{Masse\_soufre\_journalier\_t} = \text{Volume\_soufre\_journalier\_m³} \times \rho_{\text{soufre}}
    $$
    Où $\rho_{\text{soufre}} \approx 1.8 \text{ t/m³}$.

3.  **Calcul du débit horaire de soufre :**
    On divise la masse journalière par 24 heures.
    $$
    \text{Debit\_soufre\_horaire\_tph} = \frac{\text{Masse\_soufre\_journalier\_t}}{24 \text{ h}}
    $$

*   **Feature créée :** `Debit_soufre_horaire_tph`

### Étape 2 : Estimation du Débit de Gaz Total à l'Entrée (m³/h)

**But :** Déterminer le volume total des gaz qui entrent dans le convertisseur.

*   **Approximation :** Le débit d'air mesuré est utilisé comme approximation du débit total de gaz entrant dans le convertisseur.
    $$
    \text{Debit\_gaz\_Nm3h} = \text{Air Nm³/h}
    $$

*   **Feature créée :** `Debit_gaz_Nm3h` (équivalent à `Air Nm³/h`)

### Étape 3 : Calcul du Volume de SO₂ Produit (m³/h)

**But :** Estimer le volume de SO₂ généré à partir du débit de soufre, en se basant sur la stœchiométrie de la réaction de combustion.

1.  **Calcul des moles de soufre consommées par heure :**
    On convertit le débit massique horaire de soufre en moles.
    $$
    \text{Moles\_S\_par\_heure} = \frac{\text{Debit\_soufre\_horaire\_tph (t/h)} \times 1000 \text{ (kg/t)}}{\text{M}_{\text{S}}}
    $$
    Où M<sub>S</sub> est la masse molaire du soufre (environ 32.06 kg/mol).

2.  **Calcul des moles de SO₂ produites :**
    La réaction de combustion est $ \text{S} + \text{O}_2 \rightarrow \text{SO}_2 $. La stœchiométrie est de 1:1.
    $$
    \text{Moles\_SO2\_par\_heure} = \text{Moles\_S\_par\_heure}
    $$

3.  **Calcul du volume de SO₂ produit (en m³/h) :**
    On convertit les moles de SO₂ en volume en utilisant le volume molaire standard des gaz.
    $$
    \text{Volume\_SO2\_production\_Nm3h} = \text{Moles\_SO2\_par\_heure} \times V_m
    $$
    Où $V_m$ est le volume molaire d'un gaz aux conditions normales (environ 0.0224 m³/mol).

*   **Feature créée :** `Volume_SO2_production_Nm3h`

### Étape 4 : Calcul de la Concentration de SO₂ à l'Entrée du Convertisseur (%)

**But :** Déterminer la proportion volumique de SO₂ dans le mélange gazeux total entrant dans le convertisseur.

*   **Formule :** Ratio du volume de SO₂ produit sur le volume total de gaz entrant, exprimé en pourcentage.
    $$\text{SO2\_pct\_entree} = \left( \frac{\text{Volume\_SO2\_production\_Nm3h}}{\text{Debit\_gaz\_Nm3h}} \right) \times 100 \%
    $$

*   **Feature créée :** `SO2_pct_entree`

### Étape 5 : Calcul de la Concentration de SO₂ à la Sortie du Convertisseur (%)

**But :** Déterminer la proportion volumique de SO₂ restant après le passage dans le convertisseur.

1.  **Récupération de la mesure brute :** Utilisation de la valeur `Concentration de SO2 dans la tour finale (ppm)`.

2.  **Conversion de ppm en pourcentage (%):**
    $$
    \text{SO2\_stack\_vol\_pct} = \frac{\text{Concentration de SO2 dans la tour finale (ppm)}}{10000}
    $$

*   **Feature créée :** `SO2_stack_vol_pct`

### Étape 6 : Calcul du Taux de Conversion Global

**But :** Calculer la proportion de SO₂ qui a été effectivement convertie en SO₃.

*   **Formule de calcul :**
    $$
    \text{Taux\_conv\_global} = \left( 1 - \frac{\text{SO2\_stack\_vol\_pct}}{\text{SO2\_pct\_entree}} \right) \times 100 \%
    $$

*   **Explication :** Le taux de conversion est calculé comme 100% moins la proportion de SO₂ qui n'a pas réagi (la proportion de SO₂ à la sortie par rapport à l'entrée). Si `SO2_pct_entree` est élevé et `SO2_stack_vol_pct` est faible, le taux de conversion sera proche de 100%.

*   **Feature clé cible :** `Taux_conv_global`

---

Ces étapes constituent le pipeline complet pour passer des données brutes de SCADA aux indicateurs de performance nécessaires à la modélisation.