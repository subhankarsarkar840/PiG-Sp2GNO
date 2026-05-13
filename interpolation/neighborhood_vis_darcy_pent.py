x_ngr = X_f_train[ngr1_d[0:nr],:]
import matplotlib.pyplot as plt;plt.figure(); plt.scatter(X_f_train[:,0].cpu(), X_f_train[:,1].cpu()); plt.scatter(x[:,0].cpu(), x[:,1].cpu()); plt.scatter(x_ngr[:,0].cpu(), x_ngr[:,1].cpu(), color='red'); plt.savefig('interior.png')



plt.scatter(x_f_train[np.where(BC_flags==1)[0],0].cpu() , x_f_train[np.where(BC_flags==1)[0],1].cpu(), c= y_pred[np.where(BC_flags==1)[0]].detach().cpu()); plt.savefig('boundarypoints.png')