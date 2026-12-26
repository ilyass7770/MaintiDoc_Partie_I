# MaintiDoc · Assistant documentaire multimodal

**Partie I.** Interroger un PDF en français, retrouver une figure à partir d’une photographie, puis ouvrir la page qui justifie la réponse. Le corpus de démonstration est la version de 11 pages de *Attention Is All You Need* fournie avec l’activité. La note technique contient le corrigé de démonstration et les limites.

## Démarrage

Depuis le répertoire contenant `compose.yaml`, avec Docker Engine ou Docker Desktop et Docker Compose v2, exécuter :

```sh
docker compose up --build -d
docker compose logs -f index-demo
```

Ouvrir <http://localhost:8501> lorsque `index-demo` a terminé. Le premier démarrage requiert Internet pour les images, les paquets Python et les poids sur Hugging Face et Ollama. Prévoir plusieurs Go de téléchargements et un hôte disposant de mémoire pour exécuter Qwen 7B sur CPU. Le temps dépend de la machine. Les volumes conservent les poids et les index lors des redémarrages.

1. PostgreSQL crée les tables puis importe `sql/02-demo.sql` sur un volume vide. Ce fichier contient le PDF, ses 149 blocs, les aperçus et les vecteurs lexicaux précalculés.
2. Le service `models` télécharge les deux modèles Qwen. Le service `index-demo` calcule les descriptions, les embeddings E5 et CLIP, puis valide la transaction.
3. Streamlit démarre sur l’interface locale. Le panneau **Corpus** permet ensuite de charger un autre PDF. Choisir **Indexer le PDF**, puis poser une question. Le sélecteur change le document et son historique de conversation. Une photo facultative ajoute une recherche image-à-image parmi les illustrations du PDF actif.

Pour identifier un démarrage interrompu :

```sh
docker compose ps -a
docker compose logs --tail=50 models index-demo app db
```

Après avoir corrigé la cause (connexion, espace disque, mémoire), relancer `docker compose up -d`. Une ingestion interrompue laisse le dernier état validé intact. Pour arrêter en conservant les données, utiliser `docker compose down`.

## Démonstration guidée

| Question à poser | Élément à contrôler dans le PDF |
| --- | --- |
| Combien de couches identiques le décodeur contient-il ? | Page 3, paragraphe « Decoder », N = 6. |
| Quelle différence la figure 2 illustre-t-elle entre les deux mécanismes d’attention ? | Page 4. À gauche se trouve l’attention par produit scalaire mis à l’échelle. À droite, plusieurs têtes opèrent en parallèle. |
| Dans le tableau 2, quels scores BLEU obtient Transformer (big) en anglais–allemand et anglais–français ? | Page 8, dernière ligne. EN-DE = 28,4 et EN-FR = 41,0. |
| Que signifie le voyant orange de ma presse hydraulique ? | Preuve insuffisante avec cet article. Demander le modèle de presse et la page du manuel décrivant les voyants. |

Ces réponses sont des références de correction vérifiées à la lecture du document. La formulation et le choix des preuves par le modèle peuvent varier. Ouvrir chaque source sous la réponse et vérifier le passage, la colonne du tableau ou le visuel. Pour tester la photo, copier le schéma de la page 3 en PNG, le joindre et demander quelle figure lui correspond.

## Organisation du code

| Fichier | Responsabilité |
| --- | --- |
| `maintidoc/extract.py` | Blocs de texte, tableaux, illustrations, coordonnées et rendus des régions. |
| `maintidoc/ingest.py` | Lecteur LlamaIndex personnalisé, découpage, orchestration de l’indexation et transaction par PDF. |
| `maintidoc/models.py` | Encodeurs E5 et CLIP sur CPU, légendage par Qwen2.5-VL via Ollama. |
| `maintidoc/db.py`, `lexical.py` | Accès paramétré à PGVector, fusion des classements lexicaux, sémantiques et visuels. |
| `maintidoc/agent.py`, `proof.py` | Outils LangChain, mémoire courte par document, génération structurée, validation des références et des extraits. |
| `app.py` | Téléversement, question/photo, preuves et pages consultables. |
| `sql/` | Schéma PostgreSQL et corpus de démonstration importable avec pgvector. |
| `tests/` | Tests hors ligne et scénarios d’intégration à exécuter avec les services. |

L’empreinte SHA-256 identifie la version binaire du document. Une clé de bloc identifie l’extrait sur sa page. Les légendes générées sont affichées séparément de la source originale. L’opérateur PGVector de distance cosinus sert à la recherche exacte sur le petit corpus. Les classements indépendants sont fusionnés par somme de rangs réciproques, avec k = 60. Le texte de la requête est encodé avec le préfixe E5 `query:` et celui des passages avec `passage:`. Pour CLIP, l’agent fournit des mots-clés anglais ou l’interface transmet les pixels de la photo.

## Vérification

Dans le conteneur démarré :

```sh
docker compose exec app python -m unittest tests.test_corpus -v
docker compose exec app python -m unittest tests.live -v
docker compose exec db psql -U maintidoc -d maintidoc -c "SELECT kind, count(*), count(visual) FROM blocks GROUP BY kind;"
docker compose exec db psql -U maintidoc -d maintidoc -c "SELECT filename, ready, (SELECT count(*) FROM passages WHERE doc=d.id) AS passages FROM documents d;"
```

Pour le seul PDF de démo, on attend 143 blocs de texte, 3 blocs image et 3 tableaux. Les 3 images ont un vecteur CLIP après enrichissement. Le document doit être marqué `ready = t`. Le nombre de passages sémantiques peut dépasser le nombre de blocs.

Pour rejouer seulement les vérifications d’extraction hors Docker, installer Python 3.11 ou 3.12, puis `pip install PyMuPDF==1.26.6 scikit-learn==1.7.2 "pydantic>=2,<3"` et exécuter `python -m unittest tests.test_corpus -v` depuis ce répertoire. Pour recréer les données SQL à partir de l’article :

```sh
python -m maintidoc.seed demo/attention.pdf sql/02-demo.sql
```

## Périmètre de la Partie I

Démonstration locale mono-utilisateur. La base et Ollama sont accessibles depuis le réseau interne de Compose. Seul Streamlit publie un port sur la boucle locale. Les manuels du technicien peuvent remplacer l’article. Une page scannée est traitée comme une image ; la transcription OCR exhaustive, les tableaux très irréguliers et les figures vectorielles sans légende demandent un traitement complémentaire. Les extraits visuels facilitent le contrôle des unités, des indices et des exposants.

Le modèle peut retenir une citation authentique qui soutient mal son interprétation. L’utilisateur peut contrôler l’affirmation dans le PDF. Une ressemblance entre une photo et un schéma sert à retrouver une source. Toute signification de voyant doit être documentée pour le modèle d’équipement concerné. La consultation de l’historique via MCP et la création de tickets après validation humaine relèvent de l’étape 3. L’application de la partie I ne dispose que d’outils de recherche.
