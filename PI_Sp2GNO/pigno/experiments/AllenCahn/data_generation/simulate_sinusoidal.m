clear; close all; clc;

% Define the 3 problem configurations
configs = {
    struct('T', 5, 'N', 104, 'a', [3 3], 'eps', 1), ...
    struct('T', 1, 'N', 50,  'a', [1 1], 'eps', 0.01), ...
    struct('T', 1, 'N', 100, 'a', [1 1], 'eps', 0.1)
};

% Define the 2 initial conditions
ic_types = {'LowFreq', 'HighFreq'};

for ic_idx = 1:length(ic_types)
    % Create folder for the current IC
    folder_name = ['IC_', ic_types{ic_idx}];
    if ~exist(folder_name, 'dir'), mkdir(folder_name); end
    
    for cfg_idx = 1:length(configs)
        % Load parameters
        cfg = configs{cfg_idx};
        T = cfg.T; N = cfg.N; a = cfg.a; epsilon = cfg.eps;
        k = 6; J = [2^k 2^k];
        x = (0:a(1)/J(1):a(1))'; y = (0:a(2)/J(2):a(2))';
        [xx, yy] = meshgrid(y, x);
        
        % Set Initial Condition
        if strcmp(ic_types{ic_idx}, 'LowFreq')
            u0 = sin(xx) .* cos(pi*yy/8);
        else
            u0 = sin(xx) .* cos(4*pi*yy);
        end
        
        % Run Simulation
        [t, ut] = pde_twod_Gal(u0, T, a, N, J, epsilon, @(u) u-u.^3);
        sol = ut;
        
        % Plotting
        fig = figure('Visible', 'off'); % Don't pop up windows
        index = 1;
        % Plot 9 frames: step 0, 5, 10, 15, 20, 25, 30, 35, 40
        plot_indices = 1:5:41; 
        % Ensure we don't exceed available steps
        plot_indices = plot_indices(plot_indices <= size(sol, 3));
        
        for i = plot_indices
            subplot(3,3,index); imagesc(sol(:,:,i)); colorbar();
            title(['Step ', num2str(i-1)]);
            index = index + 1;
        end
        
        % Save Plot
        Dt = T/N;
        filename = sprintf('%s/T=%g_N=%d_Dt=%.4f_eps=%g.png', folder_name, T, N, Dt, epsilon);
        saveas(fig, filename);
        close(fig);
        fprintf('Saved: %s\n', filename);
    end
end

function [t,ut]=pde_twod_Gal(u0,T,a,N,J,epsilon,fhandle)
    Dt=T/N; t=[0:Dt:T]'; ut=zeros(J(1)+1,J(2)+1,N+1);
    % set linear operators
    lambdax=2*pi*[0:J(1)/2 -J(1)/2+1:-1]'/a(1);
    lambday=2*pi*[0:J(2)/2 -J(2)/2+1:-1]'/a(2);
    [lambdaxx, lambdayy]=meshgrid(lambday,lambdax);
    M=epsilon*(lambdaxx.^2+lambdayy.^2); EE=1./(1+Dt*M);
    ut(:,:,1)=u0; u=u0(1:J(1),1:J(2)); uh=fft2(u); % set initial data
    for n=1:N, % time loop
        fhu=fft2(fhandle(u)); % compute fhat
        uh_new=EE.*(uh+Dt*fhu);
        u=real(ifft2(uh_new)); ut(1:J(1), 1:J(2), n+1)=u; uh=uh_new;
    end
ut(J(1)+1,:,:)=ut(1,:,:); ut(:,J(2)+1,:)=ut(:,1,:); % make periodic
end
