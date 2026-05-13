clear; close all; clc;

% Test data parameters (T=3, N=150, other params same as training)
T = 3; N = 150; a = [1 1]; k = 6; J = [2^k 2^k]; epsilon = 0.01;
x = (0:a(1)/J(1):a(1))'; y = (0:a(2)/J(2):a(2))';

sample = 100;
initial = zeros(numel(x), numel(y), sample);
sol = zeros(numel(x), numel(y), N+1, sample);

% Create test_data folder
if ~exist('test_data', 'dir'), mkdir('test_data'); end

for i = 1:sample
    if mod(i, 10) == 0, fprintf('Generating test sample %d/%d\n', i, sample); end
    u0 = RandField_Matern(0.1, 0.1, 5, 0.1, 0, k, 1);
    [t, ut] = pde_twod_Gal(u0, T, a, N, J, epsilon, @(u) u - u.^3);

    initial(:,:,i) = u0;
    sol(:,:,:,i) = ut;
end

% Construct data filename with parameters
Dt = T/N;
data_filename = sprintf('test_data/Allen_Cahn_test_T=%g_N=%d_Dt=%.4f_eps=%g_S=%d.mat', T, N, Dt, epsilon, sample);
save(data_filename, 't', 'x', 'sol', 'initial', '-v7.3')
fprintf('Test data saved as: %s\n', data_filename);

% Plot only first 5 samples
for s = 1:5
    figure(s);
    index = 1;
    % Plot 9 frames evenly spaced
    plot_indices = round(linspace(1, min(N+1, 151), 9));
    for i = plot_indices
        subplot(3,3,index); imagesc(sol(:,:,i,s)); colorbar();
        title(['Step ', num2str(i-1)]);
        index = index + 1;
    end
    
    % Save the plot automatically with parameter names in test_data folder
    plot_filename = sprintf('test_data/Sample%d_T=%g_N=%d_Dt=%.4f_eps=%g.png', s, T, N, Dt, epsilon);
    saveas(gcf, plot_filename);
    fprintf('Plot saved as: %s\n', plot_filename);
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
