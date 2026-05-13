'''
Kuramoto-Sivashinsky system model
===
Distributed by: Notre Dame CICS (MIT Liscense)
- Associated publication:
url: http://www.sciencedirect.com/science/article/pii/S0021999119307612
doi: https://doi.org/10.1016/j.jcp.2019.109056
github: https://github.com/cics-nd/ar-pde-cnn
===
'''
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from utils.KS1D_time_varring.args import Parser
# from nn.denseEDcirc import DenseED
# from nn.bayesNN import BayesNN
# from nn.swag import SwagNN
# from nn.ksFiniteDifference import KSIntegrate

from utils.KS1D_time_varring.utils import mkdirs
from utils.KS1D_time_varring.ksLoader import KSLoader
from utils.KS1D_time_varring.post import plotPred, plotSamples, plotPred_1

from torch.optim.lr_scheduler import ExponentialLR
import torch
import torch.nn.functional as F
import numpy as np

import torch
import torch.nn.functional as F
import numpy as np
import os, time
from utils.KS1D_time_varring.prepare_data_batch import InputPrepSp2GNO
from models.KS1D_time_varrying.Sp2GNO_frigate_batched import GraphFNO
from utils.KS1D_time_varring.gradfree_fun_1d_gemini_2 import gradientfree
from utils.logging_utils import *
import json


prep_input = InputPrepSp2GNO()

def train(args, model, gradfreefun, train_loader, optimizer, dt=0.1, tsteps=5, tback=2, tstart=0):
    '''
    Trains the model
    Args:
        args (argparse): object with programs arguements
        model (PyTorch model): SWAG DenseED model to be tested
        ksInt (KSIntegrate): K-S system time integrator
        train_loader (dataloader): dataloader with training cases (use createTrainingLoader)
        optimizer (Pytorch Optm): optimzer
        dt (float): current time-step size of the model (used to progressively increase time-step size)
        tsteps (np.array): number of timesteps to predict for
        tback (np.array): number of timesteps to forward predict before back prop
        tstart (np.array): time-step to start updating model (kept at 0 for now)
    Returns:
        loss_total (float): negative log joint posterior
        mse_total (float): mean square error between the prediction and time-integrator
    '''
    model.train()

    loss_total = 0
    mse_total = 0
    # Mini-batch loop
    for batch_idx, input in enumerate(train_loader):
        input = input.to(args.device)
        loss = 0
        # breakpoint()
        batch = prep_input.make_input(input).to(args.device)
        # Loop for number of timesteps
        optimizer.zero_grad()

        for i in range(tsteps[batch_idx]):
            batch.x = input[:,-args.nic:,:].permute(0,2,1)
            uPred = model(batch).permute(0,2,1)

            # uPred = model(input[:,-2:,:])
            
            if(i < tstart[batch_idx]):
                # Don't calculate residual, just predict forward
                input = input[:,-int(args.nic-1):,:].detach()
                input0 = uPred[:,0,:].unsqueeze(1).detach()
                input = torch.cat([input,  input0], dim=1)
                batch.x = input.permute(0,2,1)
            else:
                # Calculate loss
                # Start with implicit time integration
                # ustar = ksInt.crankNicolson(uPred, input[:,-1:,:], dt)
                # Calc. loss
                # log_joint = model.calc_neg_log_joint(uPred, ustar, len(train_loader))

                log_joint =  gradfreefun.loss(input.permute(0,2,1)[:,:,-2].unsqueeze(-1), batch.pos[0,:].unsqueeze(-1) , uPred.permute(0,2,1), dt)
                loss = loss + log_joint

                loss_total = loss_total + loss.data.item()
                # mse_total += F.mse_loss(uPred.detach(), ustar.detach()).item() # MSE for scheduler

                # Back-prop through two timesteps
                if((i+1)%tback[batch_idx] == 0):
                    loss.backward()
                    loss = 0

                    optimizer.step()
                    optimizer.zero_grad()
                    input = input[:,-int(args.nic-1):,:].detach()
                    input0 = uPred[:,0,:].unsqueeze(1).detach()
                    input = torch.cat([input,  input0], dim=1)
                    batch.x = input.permute(0,2,1)
                else:
                    input0 = uPred[:,0,:].unsqueeze(1)
                    input = torch.cat([input,  input0], dim=1)
                    batch.x = input.permute(0,2,1)

        if(batch_idx % 10 == 1):
            print("Epoch {}, Mini-batch {}/{} ({}%) ".format(epoch, batch_idx, \
                len(train_loader), int(100*batch_idx/len(train_loader))))

    return loss_total/len(train_loader), mse_total/len(train_loader)

def test(args, model, test_loader, tstep=100):
    '''
    Tests the deterministic model
    Args:
        args (argparse): object with programs arguements
        model (PyTorch model): SWAG DenseED model to be tested
        test_loader (dataloader): dataloader with test cases (use createTestingLoader)
        tstep (int): number of timesteps to predict for
    Returns:
        u_out (torch.Tensor): [d x tstep x nel] predicted quantities
        u_target (torch.Tensor): [d x tstep x nel] respective target values loaded from simulator
    '''
    model.eval()
    mb_size = int(len(test_loader.dataset)/len(test_loader))
    u_out = torch.zeros(len(test_loader.dataset), tstep+1, args.nel)
    u_target = torch.zeros(len(test_loader.dataset), tstep+1, args.nel)

    for bidx, (input0, uTarget0) in enumerate(test_loader):
        input = input0.to(args.device)
        u_out[bidx*mb_size:(bidx+1)*mb_size,0,:] = input[:,0]
        u_target[bidx*mb_size:(bidx+1)*mb_size] = uTarget0.cpu()

        # Auto-regress
        batch = prep_input.make_input(input).to(args.device)

        for t_idx in range(tstep):
            batch.x = input[:,-args.nic:,:].permute(0,2,1)
            uPred = model(batch).permute(0,2,1)
            u_out[bidx*mb_size:(bidx+1)*mb_size,t_idx+1,:] = uPred[:,0].cpu()
            
            input = input[:,-int(args.nic-1):,:].detach()
            input0 = uPred[:,0,:].unsqueeze(1).detach()
            input = torch.cat([input,  input0], dim=1)
            batch.x = input.permute(0,2,1)

    return u_out, u_target


def testSample(args, swag_nn, test_loader, tstep=100, n_samples=10):
    '''
    Tests the samples of the Bayesian SWAG model
    Args:
        args (argparse): object with programs arguements
        model (PyTorch model): DenseED model to be tested
        test_loader (dataloader): dataloader with test cases (use createTestingLoader)
        tstep (int): number of timesteps to predict for
        n_samples (int): number of model samples to draw
    Returns:
        u_out (torch.Tensor): [d x nsamples x tstep x nel] predicted quantities of each sample
        u_target (torch.Tensor): [d x tstep x nel] respective target values loaded from simulator
    '''
    mb_size = int(len(test_loader.dataset)/len(test_loader))
    u_out = torch.zeros(len(test_loader.dataset), n_samples, tstep+1, args.nel)
    u_target = torch.zeros(len(test_loader.dataset), tstep+1, args.nel)

    for i in range(n_samples):
        model = swag_nn.sample(diagCov=True) # Use diagonal approx. only when training
        model.eval()

        for bidx, (input0, uTarget0) in enumerate(test_loader):
            input = input0.to(args.device)
            u_out[bidx*mb_size:(bidx+1)*mb_size, i, 0, :] = input[:,0]
            if(i == 0):
                u_target[bidx*mb_size:(bidx+1)*mb_size] = uTarget0[:,:tstep+1]
            # Auto-regress
            for tidx in range(tstep):
                uPred = model(input[:,-args.nic:,:])
                u_out[bidx*mb_size:(bidx+1)*mb_size, i, tidx+1] = uPred[:,0].detach().cpu()
                
                input = input[:,-int(args.nic-1):,:].detach()
                input0 = uPred[:,0,:].unsqueeze(1).detach()
                input = torch.cat([input,  input0], dim=1)

    return u_out, u_target

if __name__ == '__main__':

    # Parse arguements
    log_folder , path_model, path_image_test = create_log_folder('KS1D_time_varrying')
    setup_logging(log_folder)
    # Parse arguements
    args = Parser().parse()
    with open(log_folder  + "/args.txt", 'w') as args_file:
         json.dump(vars(args), args_file, indent=4)
    use_cuda = "cpu"
    if(torch.cuda.is_available()):
        use_cuda = "cuda"
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.ckpt_dir = path_model
    args.pred_dir = path_image_test


    logging.info("Torch device:{}".format(args.device))
    logging.info('Arguments:')
    for key, value in vars(args).items():
        logging.info(f"{key}: {value}")

    # Domain settings, matches solver settings
    x0 = 0
    x1 =  22*np.pi
    n = args.nel - 1
    x_f_train = 22*torch.pi* torch.linspace(-n / 2, n / 2, n + 1) / n
    x_f_train = x_f_train.unsqueeze(-1).to(args.device)
    args.dx = (x1 - x0)/args.nel
  
    # Create training/testing loaders
    ksLoader = KSLoader()
    training_loader = ksLoader.createTrainingLoaderInitial(args.ntrain, x0, x1, args.nel, args.batch_size)
    
    test_cases = np.arange(1,5+1e-8,1).astype(int) # Some validation/test data
    testing_loader = ksLoader.createTestingLoader(args.data_dir, test_cases, batch_size=args.test_batch_size)

    # Create DenseED model
    # denseED = DenseED(in_channels=args.nic, out_channels=args.noc,
    #                     blocks=args.blocks,
    #                     growth_rate=args.growth_rate, 
    #                     init_features=args.init_features,
    #                     bn_size=args.bn_size,
    #                     drop_rate=args.drop_rate,
    #                     bottleneck=False,
    #                     out_activation=None).to(args.device)
    # # Bayesian neural network
    # bayes_nn = BayesNN(args, denseED)
    # # Stochastic weighted averages
    # swag_nn = SwagNN(args, bayes_nn, full_cov=True, max_models=args.swag_max)

    model = GraphFNO(num_fourier_layers=4, 
                     width=32, 
                     N=args.nel,
                    num_freq=24,
                    device=args.device).to(args.device)
    
    # Create optimizer and learning rate scheduler
    # parameters = [{'params': [bayes_nn.model.log_beta], 'lr': args.lr_beta},
    #                 {'params': bayes_nn.model.features.parameters()}]
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    # Learning rate scheduler
    scheduler = ExponentialLR(optimizer, gamma=0.995)

    # import pdb; pdb.set_trace()
    # If we are starting from a specific epoch, attempt to load a model
    if(args.epoch_start > 0):
        optimizer, scheduler = model.loadModel(args.epoch_start, optimizer, scheduler, file_dir=args.ckpt_dir)

    # Create Ks time integrator
    # Here we will use 4th order finite differences for spacial derivatives
    # ksInt = KSIntegrate(args.dx, grad_kernels=[5, 5, 7], device=args.device)

    gradfreefun = gradientfree(x_f_train)
    # Progressively increase the time step to help stabilize training
    dtStep = 50
    dtArr = np.linspace(np.log10(args.dt)-3, np.log10(args.dt), dtStep)
    dtArr = 10**(dtArr)

    # ========== Epoch loop ============
    for epoch in range(args.epoch_start+1, args.epochs + 1):

        # if(epoch == args.swag_start):
        #     print('Starting to sample weights every {:d} epochs'.format(args.swag_freq))
        #     # Mannually set learning rate to swag sampling rate
        #     parameters = [{'params': [bayes_nn.model.log_beta], 'lr': args.swag_lr_beta},
        #             {'params': bayes_nn.model.features.parameters()}]
        #     optimizer = torch.optim.Adam(parameters, lr=args.swag_lr, weight_decay=0.0)

        dt =  dtArr[min(epoch, dtArr.shape[0]-1)]
        # Number of timesteps to predict forward
        tsteps = np.random.randint(4, int(990*min(epoch/100, 1) + 10), len(training_loader))
        # Back-prop interval
        tback = np.zeros((len(training_loader)))+ 2
        # Time-step to start training at
        tstart = (np.random.rand(tsteps.shape[0])*tsteps - tsteps/4).astype(int)
        tstart = np.maximum(np.zeros(tsteps.shape[0]), tstart)
        # tstart  = np.zeros(tsteps.shape[0])
        
        # Train network 
        loss, mse = train(args, model, gradfreefun, training_loader, optimizer, \
            dt, tsteps, tback, tstart)
        logging.info("Epoch: {}, Train Physics Loss: {:0.5E}" \
            .format(epoch, loss))

        # # Sample model parameters for SWAG posterior approx.
        # if(epoch >= args.swag_start and epoch % args.swag_freq == 0):
        #     swag_nn.collect()
        
        # If not sampling weights we can adjust the learning rate
        if (epoch < args.swag_start):
            # Update the learning rate
            scheduler.step()
        
        # Testing
        if(epoch % args.plot_freq == 0):
            with torch.no_grad():
                uPred, uTarget = test(args, model, testing_loader, tstep=1000)
            

            test_mse = torch.mean((uPred - uTarget) ** 2)/torch.mean(uTarget ** 2)
            logging.info("validation is completed!!")
            logging.info("Epoch: {}, Loss: {:0.5E}, Test MSE: {:0.5E}" \
            .format(epoch, loss, test_mse))
            # Construct domain for plotting
            tTest = np.linspace(0, (1000)*dt, 1001)
            xTest = np.linspace(x0, x1, args.nel)
            # for case in range(min(3, uPred.size(0))):
            plotPred_1(args, tTest, xTest, uPred.detach().numpy(), uTarget.detach().numpy(), test_mse, epoch)
                               #(args, t, xT, uPred, uTarget, epoch=0, case_ids=None)
        
            # # Plot samples from swag
            # if(epoch > args.swag_start):
            #     with torch.no_grad():
            #         uPred, uTarget = testSample(args, model, testing_loader, tstep=1000, n_samples=8)

            #     for case in range(min(2, uPred.size(0))):
            #         plotSamples(args, tTest, xTest, uPred.detach().numpy(), uTarget.detach().numpy(), case=case, epoch=epoch)
            
        # Save model periodically
        if(epoch % args.ckpt_freq == 0):
            model.saveModel(int(epoch), optimizer, scheduler, file_dir=args.ckpt_dir)
