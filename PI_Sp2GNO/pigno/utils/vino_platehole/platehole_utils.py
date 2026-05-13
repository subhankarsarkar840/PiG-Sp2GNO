import os
import numpy as np
def construct_model_data():
    plate_length = 5.
    plate_width = 5.
    num_pts_x = 200
    num_pts_y = 200
    # model_data dictionary
    model_data = dict()
    model_data["beam"] = dict()
    model_data["beam"]["length"] = plate_length
    model_data["beam"]["width"] = plate_width
    model_data["beam"]["num_refinements"] = 5
    model_data["beam"]["numPtsU"] = num_pts_x
    model_data["beam"]["numPtsV"] = num_pts_y
    model_data["beam"]["traction"] = np.ones_like(np.linspace(0, plate_width, num_pts_y))
    model_data["beam"]["E"] = 100
    model_data["beam"]["nu"] = 0.25
    model_data["beam"]["state"] = "plane stress"

    model_data["n_train"] = 1000
    model_data["n_test"] = 200
    model_data["n_data"] = model_data["n_train"] + model_data["n_test"]
    model_data["n_dataset"] = 1200
    model_data["batch_size"] = 20
    model_data["batch_size_BFGS"] = 50
    model_data["num_epoch"] = 1  # 2000
    model_data["num_epoch_LBFGS"] = 100
    # model_data["nrg"] = random.PRNGKey(0)
    model_data["data_type"] = 'float32'

    model_data["fno"] = dict()
    model_data["fno"]["mode1"] = 8
    model_data["fno"]["mode2"] = 8
    model_data["fno"]["width"] = 32
    model_data["fno"]["depth"] = 8
    model_data["fno"]["channels_last_proj"] = 128
    model_data["fno"]["padding"] = 56
    model_data["fno"]["learning_rate"] = 0.01  # 0.001
    model_data["fno"]["weight_decay"] = 1e-5
    model_data["fno"]["scheduled"] = False

    model_data["GRF"] = dict()
    model_data["GRF"]["alpha"] = 10.
    model_data["GRF"]["tau"] = 7.
    model_data["normalized"] = False
    # model_data["dir"] = os.path.abspath(os.path.join(os.path.dirname(__file__), './data/'))
    model_data["dir"] =  "/home/subhankar/PI-Sp2GNO/raw_data/VINO/Plate_hole"

    model_data["filename"] = ('PlateHole_LxW_' + str(plate_length) + "x" + str(plate_width) +
                            '_s' + str(model_data["beam"]["numPtsU"]) + "x" + str(model_data["beam"]["numPtsV"]) +
                            '_n' + str(model_data["n_dataset"]))
    model_data["path"] = os.path.join(model_data["dir"], model_data["filename"] + '.npz')
    return model_data