import numpy as np
from matplotlib import pyplot as plt
from prettytable import PrettyTable


def plot_results_seg_table():
    Eval_all = np.load('Eval_all_seg.npy', allow_pickle=True)
    Terms = ['Dice Coefficient', 'Jaccard', 'Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR',
             'NPV',
             'FDR', 'F1-Score', 'MCC']
    Dataset = ['Dataset 1', 'Dataset 2', 'Dataset 3']

    Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
    Full = ['TERMS', 'CNN', 'VGG-19', 'Resnet', 'T-EUNet++ME', 'RBO-AT-EUNet++-ME']
    Alg = ['TERMS', 'PCOA-AT-EUNet++-ME', 'AOOA-AT-EUNet++-ME', 'FOA-AT-EUNet++-ME', 'BOA-AT-EUNet++-ME',
           'RBO-AT-EUNet++-ME']

    for n in range(Eval_all.shape[0]):
        value_all = Eval_all[n, :]
        stats = np.zeros((value_all[0].shape[1] - 4, value_all.shape[0] + 4, 5))
        for i in range(4, value_all[0].shape[1] - 9):
            for j in range(value_all.shape[0] + 4):
                if j < value_all.shape[0]:
                    stats[i, j, 0] = np.max(value_all[j][:, i])
                    stats[i, j, 1] = np.min(value_all[j][:, i])
                    stats[i, j, 2] = np.mean(value_all[j][:, i])
                    stats[i, j, 3] = np.median(value_all[j][:, i])
                    stats[i, j, 4] = np.std(value_all[j][:, i])

            Table = PrettyTable()
            Table.add_column(Alg[0], Statistics)
            for k in range(5):
                Table.add_column(Alg[k + 1], stats[i, k, :])
            print('-------------------------------------------------- ', Terms[i - 4],
                  'Algorthm  for Segmentation -------------------------------------------------')
            print(Table)

            Table = PrettyTable()
            Table.add_column(Full[0], Statistics)
            Table.add_column(Full[1], stats[i, 5, :])
            Table.add_column(Full[2], stats[i, 6, :])
            Table.add_column(Full[3], stats[i, 7, :])
            Table.add_column(Full[4], stats[i, 8, :])
            Table.add_column(Full[5], stats[i, 4, :])
            print('-------------------------------------------------- ', Terms[i - 4],
                  'Comparison for Segmentation -------------------------------------------------')
            print(Table)


def Plot_Results_seg():
    Terms = ['Dice Coefficient', 'IOU', 'Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR',
             'NPV', 'FDR', 'F1-Score', 'MCC']
    Graph_Term = [0, 1, 2]  # Metrics to plot
    Algorithm = ['PCOA-AT-\nEUNet++-ME', 'AOOA-AT-\nEUNet++-ME', 'FOA-AT-\nEUNet++-ME', 'BOA-AT-\nEUNet++-ME',
                 'RBO-AT-\nEUNet++-ME']
    Classifier = ['CNN', 'VGG-19', 'Resnet', 'T-EUNet++ME', 'RBO-AT-EUNet++-ME']

    Eval = np.load('Eval_Seg_KFOLD.npy', allow_pickle=True)[0]
    Kfold = [1, 2, 3, 4, 5]  # Updated Kfold values
    colors_alg = ['#8C000F', '#0343DF', '#FC5A50', '#15B01A', '#800080']  # Algorithm colors
    colors_met = ['orange', 'teal', 'violet', 'olive', 'k']

    for m in range(len(Graph_Term)):
        Graph = Eval[:, :5, Graph_Term[m] + 4]

        # Start plotting
        plt.figure(figsize=(9, 6))
        for s in range(Graph.shape[1]):
            plt.plot(Kfold, Graph[:, s], label=Algorithm[s], color=colors_alg[s], linewidth=2, marker='o')

        # Add labels, title, and legend
        plt.xlabel('KFOLD', fontsize=12)
        plt.ylabel(Terms[Graph_Term[m]], fontsize=12)
        # Position legend at the top of the graph
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), fontsize=10, ncol=len(Classifier))

        # Alternate shading for better readability
        for i in range(len(Kfold)):
            if i % 2 == 0:
                plt.axvspan(Kfold[i] - 0.5, Kfold[i] + 0.5, color='lightgray', alpha=0.2)

        # Remove spines for a cleaner look
        for spine in plt.gca().spines.values():
            spine.set_visible(False)

        # Save and show the plot
        Path = f"./Results/{Terms[Graph_Term[m]]}_Seg_Algorthim.png"
        plt.savefig(Path, dpi=300, bbox_inches='tight')
        plt.show(block=False)
        plt.pause(2)
        plt.close()

        Graph = Eval[:, 5:, Graph_Term[m] + 4]

        # Start plotting
        plt.figure(figsize=(9, 6))
        for s in range(Graph.shape[1]):
            plt.plot(Kfold, Graph[:, s], label=Classifier[s], color=colors_met[s], linewidth=2, marker='o')

        # Add labels, title, and legend
        plt.xlabel('KFOLD', fontsize=12)
        plt.ylabel(Terms[Graph_Term[m]], fontsize=12)
        # Position legend at the top of the graph
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), fontsize=10, ncol=len(Classifier))

        # Alternate shading for better readability
        for i in range(len(Kfold)):
            if i % 2 == 0:
                plt.axvspan(Kfold[i] - 0.5, Kfold[i] + 0.5, color='lightgray', alpha=0.2)

        # Remove spines for a cleaner look
        for spine in plt.gca().spines.values():
            spine.set_visible(False)

        # Save and show the plot
        Path = f"./Results/{Terms[Graph_Term[m]]}_Seg_Method.png"
        plt.savefig(Path, dpi=300, bbox_inches='tight')
        plt.show(block=False)
        plt.pause(2)
        plt.close()


def Plot_Results():
    Terms = ['Dice Coefficient', 'IOU', 'Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR',
             'NPV', 'FDR', 'F1-Score', 'MCC']
    Graph_Term = [0, 1, 2]  # Metrics to plot
    Algorithm = ['PCOA-AT-\nEUNet++-ME', 'AOOA-AT-\nEUNet++-ME', 'FOA-AT-\nEUNet++-ME', 'BOA-AT-\nEUNet++-ME',
                 'RBO-AT-\nEUNet++-ME']
    Classifier = ['CNN', 'VGG-19', 'Resnet', 'T-EUNet++ME', 'RBO-AT-\nEUNet++-ME']

    Eval = np.load('Eval_Seg_Act.npy', allow_pickle=True)

    for m in range(len(Graph_Term)):
        Graph = Eval[4, :5, Graph_Term[m] + 4]

        # Creating the bar chart for Algorithm comparison
        fig, ax = plt.subplots(figsize=(8, 5))
        fig.set_facecolor('#DFF2D8')  # Light green background
        ax.set_facecolor('#DFF2D8')  # Light green plot area

        bars = plt.bar(Algorithm, Graph, color='navy', width=0.5)

        # Add text labels on top of bars
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, yval, f'{yval:.2f}', ha='center', va='bottom', fontsize=12,
                    fontweight='bold')

        plt.ylabel(Terms[Graph_Term[m]], fontsize=12)

        # Remove unnecessary spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Bold X and Y axis
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)

        # Add arrow-style axis lines
        ax.annotate("", xy=(0, 0), xycoords="axes fraction", xytext=(1, 0),
                    textcoords="axes fraction", arrowprops=dict(arrowstyle="<-", linewidth=1.5))
        ax.annotate("", xy=(0, 0), xycoords="axes fraction", xytext=(0, 1),
                    textcoords="axes fraction", arrowprops=dict(arrowstyle="<-", linewidth=1.5))

        # Save and show the plot
        Path = f"./Results/Activation_{Terms[Graph_Term[m]]}_Seg_ALG.png"
        plt.savefig(Path, dpi=300, bbox_inches='tight')
        plt.show(block=False)
        plt.pause(2)
        plt.close()

        # Creating the bar chart for Classifier comparison
        Graph = Eval[4, 5:, Graph_Term[m] + 4]
        fig, ax = plt.subplots(figsize=(8, 5))
        fig.set_facecolor('#F4E1D2')  # Soft peach background
        ax.set_facecolor('#F4E1D2')  # Soft peach plot area

        Bar_Color = '#4682B4'
        bars = plt.bar(Classifier, Graph, color=Bar_Color, width=0.5)

        # Add text labels on top of bars
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, yval, f'{yval:.2f}', ha='center', va='bottom', fontsize=12,
                    fontweight='bold')

        plt.ylabel(Terms[Graph_Term[m]], fontsize=12)

        # Remove unnecessary spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Bold X and Y axis
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)

        # Add arrow-style axis lines
        ax.annotate("", xy=(0, 0), xycoords="axes fraction", xytext=(1, 0),
                    textcoords="axes fraction", arrowprops=dict(arrowstyle="<-", linewidth=1.5))
        ax.annotate("", xy=(0, 0), xycoords="axes fraction", xytext=(0, 1),
                    textcoords="axes fraction", arrowprops=dict(arrowstyle="<-", linewidth=1.5))

        # Save and show the plot
        Path = f"./Results/Activation_{Terms[Graph_Term[m]]}_Seg_Method.png"
        plt.savefig(Path, dpi=300, bbox_inches='tight')
        plt.show(block=False)
        plt.pause(2)
        plt.close()


def plot_results_conv():
    conv = np.load('Fitness.npy', allow_pickle=True)

    Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
    Algorithm = ['PCOA-AT-EUNet++-ME', 'AOOA-AT-EUNet++-ME', 'FOA-AT-EUNet++-ME', 'BOA-AT-EUNet++-ME',
                 'RBO-AT-EUNet++-ME']
    color = ['green', 'cyan', 'deeppink', 'green', 'k']
    markerfacecolor = ['red', 'green', 'cyan', 'y', 'black']
    Value = np.zeros((conv.shape[0], 5))
    for j in range(conv.shape[0]):
        Value[j, 0] = np.min(conv[j, :])
        Value[j, 1] = np.max(conv[j, :])
        Value[j, 2] = np.mean(conv[j, :])
        Value[j, 3] = np.median(conv[j, :])
        Value[j, 4] = np.std(conv[j, :])

    Table = PrettyTable()
    Table.add_column("Statistical", Statistics)
    for j in range(len(Algorithm)):
        Table.add_column(Algorithm[j], Value[j, :])
    print('--------------------------------------- Statistical Analysis ---------------------------------------')
    print(Table)

    fig = plt.figure()
    fig.canvas.manager.set_window_title('Convergence')
    iteration = np.arange(conv.shape[1])
    for m in range(conv.shape[0]):
        plt.plot(iteration, conv[m, :], color=color[m], linewidth=3, marker='*',
                 markerfacecolor=markerfacecolor[m], markersize=8, label=Algorithm[m])
    plt.xlabel('Iteration')
    plt.ylabel('Cost Function')
    plt.legend(loc=1)
    path = "./Results/Conv.png"
    plt.savefig(path)
    plt.show(block=False)
    plt.pause(2)
    plt.close()


if __name__ == '__main__':
    plot_results_conv()
    Plot_Results()
    plot_results_seg_table()
    Plot_Results_seg()
