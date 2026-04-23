from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

from isaacsim.asset.importer.urdf import _urdf

# run this script to generate a flatten usd from urdf

urdf_interface = _urdf.acquire_urdf_interface()
import_config = _urdf.ImportConfig()

import_config.merge_fixed_joints = False
import_config.fix_base = True
import_config.make_default_prim = True
import_config.create_physics_scene = True

robot = urdf_interface.parse_urdf(
    "model/assembly-usd",
    "MK1_FB900_Full_Body_Assembly_Flattned7.urdf",
    import_config
)

result = urdf_interface.import_robot(
    "model/assembly-usd",
    "MK1_FB900_Full_Body_Assembly_Flattned7.urdf",
    robot,
    import_config,
    "model/assembly-usd/MK1_FB900_Clean.usd"
)

print("Imported to:", result)
app.close()