'''
1D Viscous Burgers' system model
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
from utils.Burgers1D_time_varring.args import Parser
from models.Burgers1D_time_varrying.Sp2GNO_frigate_batched import GraphFNO
# from nn.denseEDcirc import DenseED
# from nn.bayesNN import BayesNN
# from nn.swag import SwagNN
from utils.Burgers1D_time_varring.utils import mkdirs
from utils.Burgers1D_time_varring.burgerLoader import BurgerLoader
from utils.Burgers1D_time_varring import burgerLoader as bl
print("burgerLoader file:", bl.__file__)
print("has createTrainingLoaderInitial:", hasattr(bl.BurgerLoader, "createTrainingLoaderInitial"))

from utils.Burgers1D_time_varring.post import plotPred, plotSamples, plotPred_1

from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, ExponentialLR

import torch
import torch.nn.functional as F
import numpy as np
import time
from utils.logging_utils import *
from utils.Burgers1D_time_varring.prepare_data_batch import InputPrepSp2GNO
from utils.Burgers1D_time_varring.gradfree_fun_1d_gemini_1 import gradientfree
import json
# from utils.gradfree_fun_FD_with_IC_batched import gradientfree


prep_input = InputPrepSp2GNO()
def train(args, model, gradfreefun, train_loader, optimizer, tsteps, tback, tstart, dt=0.1):
    '''
    Trains the model
    Args:
        args (argparse): object with programs arguements
        model (PyTorch model): SWAG DenseED model to be tested
        burgerInt (BurgerIntegrate): 1D Burger system time integrator
        train_loader (dataloader): dataloader with training cases (use createTrainingLoader)
        optimizer (Pytorch Optm): optimzer
        tsteps (np.array): [mb] number of timesteps to predict for each mini-batch
        tback (np.array): [mb] number of timesteps to forward predict before back prop
        tstart (np.array): [mb] time-step to start updating model (kept at 0 for now)
        dt (float): current time-step size of the model (used to progressively increase time-step size)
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
        batch = prep_input.make_input(input).to(args.device)
        # breakpoint()
        # Loop for number of timesteps
        optimizer.zero_grad()
        for i in range(tsteps[batch_idx]):
            batch.x = input[:,-args.nic:,:].permute(0,2,1)
            uPred = model(batch).permute(0,2,1)

            
            if(i < tstart[batch_idx]):
                # Don't calculate residual, just predict forward
                input = input[:,-int(args.nic-1):,:].detach()
                input0 = uPred[:,0,:].unsqueeze(1).detach()
                input = torch.cat([input,  input0], dim=1)
                batch.x = input.permute(0,2,1)
            else:
                # Calculate loss
                # Start with implicit time integration
                # ustar = burgerInt.crankNicolson(uPred, input[:,-1:,:], dt)
                # Calc. loss
                # log_joint = F.mse_loss(uPred, ustar)
                # breakpoint()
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

    return loss_total/len(train_loader), mse_total/len(train_loader)


def test(args, model, test_loader, tstep=100):
    '''
    Tests the deterministic model
    Args:
        args (argparse): object with programs arguements
        model (PyTorch model): DenseED model to be tested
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
    log_folder , path_model, path_image_test = create_log_folder('Burgers1D_time_varrying')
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
    x1 = 1.0
    x_f_train = torch.linspace(0,1,args.nel)
    x_f_train = x_f_train.unsqueeze(-1).to(args.device)
    args.dx = (x1 - x0)/(args.nel + 1)

    # Create training loader
    cases = np.arange(0,195,1).astype(int)
    burgerLoader = BurgerLoader(dt=args.dt)
    training_loader = burgerLoader.createTrainingLoaderInitial(args.ntrain, x0, x1, args.nel, batch_size=args.batch_size)

    # Create training loader
    test_cases = np.arange(80,95,1).astype(int)
    testing_loader = burgerLoader.createTestingLoader(args.data_dir, test_cases, batch_size=5)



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
                     N=512,
                    num_freq=24,
                    device=args.device).to(args.device)
    # Optimizer
    # parameters = [{'params': [bayes_nn.model.log_beta], 'lr': args.lr_beta},
    #                 {'params': bayes_nn.model.features.parameters()}]
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    # Learning rate scheduler
    scheduler = ExponentialLR(optimizer, gamma=0.99)

    # If we are starting from a specific epoch, attempt to load a model
    if(args.epoch_start > 0):
        optimizer, scheduler = model.loadModel(args.epoch_start, optimizer, scheduler, file_dir=args.ckpt_dir)

    # Create Burger time integrator
    # Here we will use 2nd order finite differences for spacial derivatives
    # burgerInt = BurgerIntegrate(args.dx, nu=args.nu, grad_kernels=[3, 3], device=args.device)


    gradfreefun = gradientfree(x_f_train)

    # Progressively increase the time step to help stabilize training
    # dtStep = 10 
    dtStep = 25
    dtArr = np.linspace(np.log10(args.dt)-2, np.log10(args.dt), dtStep)
    dtArr = 10**(dtArr)

    # ========== Epoch loop ============
    logging.info('>>> Training network, lets rock')
    for epoch in range(args.epoch_start+1, args.epochs + 1):

        # if(epoch == args.swag_start):
        #     print('Starting to sample weights every {:d} epochs'.format(args.swag_freq))
        #     # Mannually set learning rate to swag sampling rate
        #     parameters = [{'params': [bayes_nn.model.log_beta], 'lr': args.swag_lr_beta},
        #             {'params': bayes_nn.model.features.parameters()}]
        #     optimizer = torch.optim.Adam(parameters, lr=args.swag_lr, weight_decay=0.0)
        #     scheduler = ExponentialLR(optimizer, gamma=0.75)

        dt =  dtArr[min(epoch, dtArr.shape[0]-1)]
        # Number of timesteps to predict forward
        tsteps = np.zeros(len(training_loader)).astype(int) + int(180*min(epoch/75., 1.0)) + 20
        # Back-prop interval
        tback = np.zeros((len(training_loader))) + np.random.randint(2,10,tsteps.shape[0])
        # Time-step to start training at
        tstart  = np.zeros(tsteps.shape[0])

        # Train network 
        loss, mse = train(args, model, gradfreefun, training_loader, optimizer, \
            tsteps, tback, tstart, dt=dt)
        logging.info("Epoch: {}, Physics Loss: {:0.5E}" \
            .format(epoch, loss))

        # If not sampling weights we can adjust the learning rate
        if (epoch < args.swag_start+10):
            # Update the learning rate
            scheduler.step()
            for param_group in optimizer.param_groups:
                logging.info('Epoch {}, lr: {}'.format(epoch, param_group['lr']))
        
        # Sample model parameters for SWAG posterior approx.
        # NOTE: 10 epoch burn in period with learning rate decay
        # if(epoch >= args.swag_start+10 and epoch % args.swag_freq == 0):
        #     print('Collecting model')
        #     swag_nn.collect()

        # Testing
        if(epoch % args.plot_freq == 0):
            with torch.no_grad():
                uPred, uTarget = test(args, model, testing_loader, tstep=400)

            test_mse = torch.mean((uPred - uTarget) ** 2)/torch.mean(uTarget ** 2)
            logging.info("validation is completed!!")
            logging.info("Epoch: {}, Loss: {:0.5E}, Test MSE: {:0.5E}" \
            .format(epoch, loss, test_mse))                
            # Construct domain for plotting
            tTest = np.arange(0, 400*args.dt+1e-8, args.dt)
            xTest = np.linspace(x0, x1, args.nel+1)
            # for bidx in range(5):
            #     plotPred(args, tTest, xTest, uPred[bidx].cpu().numpy(), uTarget[bidx].cpu().numpy(), epoch, bidx)

            plotPred_1(args, tTest, xTest, uPred.detach().numpy(), uTarget.detach().numpy(), test_mse, epoch) 
            
        
            # Plot samples from swag
            # if(epoch > args.swag_start):
            #     with torch.no_grad():
            #         uPred, uTarget = testSample(args, , testing_loader, tstep=400, n_samples=8)
            #     # Plot the samples
            #     plotSamples(args, tTest, xTest, uPred[0].detach().numpy(), uTarget[0].cpu().numpy(), epoch=epoch)

        # Save model periodically
        if(epoch % args.ckpt_freq == 0):
           model.saveModel(int(epoch), optimizer, scheduler, file_dir=args.ckpt_dir)
