"""Archives Drive >256 Mo : transfert public direct vers l'espace autorisé.

Les ID et tailles proviennent de l'inventaire du connecteur Drive. Le script
ne change aucun droit de partage. receive.py contrôle taille, CRC et chemins.
"""

import json
import subprocess
import sys
from pathlib import Path

records = json.loads(sys.stdin.read())
for record in records:
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("receive.py"))],
        input=json.dumps(record),
        text=True,
        check=True,
    )
