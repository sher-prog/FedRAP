import argparse
import datetime
import logging
import os
import pickle
import time

import numpy as np
import requests
import torch

from utils.data import SampleGenerator
from utils.paper2_data import Paper2Data, Paper2SampleGenerator
from utils.utils import setSeed, initLogging, loadData


def loadEngine(configuration):
    # Load engine according to the alias
    if configuration['alias'] == 'FedRAP':
        from model.model import FedRAPEngine

        load_engine = FedRAPEngine(configuration)

    return load_engine


if __name__ == '__main__':
    # Training settings
    parser = argparse.ArgumentParser()
    parser.add_argument('--alias', type=str, default='FedRAP')
    parser.add_argument('--dataset', type=str, default='movielens')
    parser.add_argument('--data_file', type=str, default='ml-100k.dat')
    parser.add_argument('--model_dir', type=str, default='results/checkpoints/{}/{}/[{}]Epoch{}.model')
    parser.add_argument('--clients_sample_ratio', type=float, default=1.0)
    parser.add_argument('--top_k', type=int, default=10)
    parser.add_argument('--decay_rate', type=float, default=0.97)
    parser.add_argument('--num_round', type=int, default=100)
    parser.add_argument('--local_epoch', type=int, default=10)
    parser.add_argument('--tol', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--min_delta', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--lr_network', type=float, default=5e-1)
    parser.add_argument('--lr_args', type=float, default=2e2)
    parser.add_argument('--latent_dim', type=int, default=32)
    parser.add_argument('--l2_regularization', type=float, default=1e-4)
    parser.add_argument('--num_negative', type=int, default=4)
    parser.add_argument('--lambda', type=float, default=0.1)
    parser.add_argument('--mu', type=float, default=0.1)
    parser.add_argument('--regular', type=str, default='l1')
    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument('--use_cuda', type=bool, default=False)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--type', type=str, default='seed')
    parser.add_argument('--comment', type=str, default='default')
    parser.add_argument('--on_server', type=bool, default=False)
    parser.add_argument('--vary_param', type=str, default='tanh')
    parser.add_argument('--paper2_eps', type=str, default=None,
                        choices=['nodp', '0.001', '0.005', '0.01', '0.05', '0.1',
                                 '0.5', '1', '2', '3', '4', '5', '10'])
    parser.add_argument('--paper2_dir', type=str, default=None) 
    parser.add_argument('--paper2_name', type=str, default='ml1m',
                        help='filename stem, e.g. anime_t1 for anime_t1.train.inter')

    args = parser.parse_args()
    if args.paper2_eps is not None and args.paper2_dir is None:
        parser.error('--paper2_dir is required when --paper2_eps is set')


    # Config
    config = vars(args)
    config['lr_network_init'] = config['lr_network']
    config['lr_args_init'] = config['lr_args']

    if config['use_cuda']:
        torch.cuda.set_device(config['device_id'])
    # Set random seed
    setSeed(config['seed'])

    # Set cuda
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # Logging.
    path = 'logs/'

    current_time = datetime.datetime.now().strftime('%Y-%m-%d %H-%M-%S')
    log_file_name = os.path.join(path,
                                 '[{}]-[{}.{}]-[{}].txt'.format(config['alias'], config['dataset'],
                                                                config['data_file'].split('.')[0], current_time))
    initLogging(log_file_name)

    # Load Data
    if config['paper2_eps'] is None:
        ratings, config['num_users'], config['num_items'] = loadData('../datasets', config['dataset'], config['data_file'])
    else:
        paper2_data = Paper2Data(config['paper2_dir'], config['paper2_eps'],
                                 config['paper2_name'])
        config['num_users'] = paper2_data.num_users
        config['num_items'] = paper2_data.num_items

    if config['paper2_eps'] is None:
        sample_generator = SampleGenerator(ratings=ratings)
        validate_data = sample_generator.validate_data
        test_data = sample_generator.test_data
    else:
        sample_generator = Paper2SampleGenerator(paper2_data)

    # create folder to save checkpoints
    checkpoint_path = 'results/checkpoints/{}/{}/'.format(config['alias'], config['dataset'])
    if not os.path.exists(checkpoint_path):
        os.makedirs(checkpoint_path)

    engine = loadEngine(config)

    logging.info(str(config))

    # DataLoader for training    
    # Initialize for training
    test_hrs, test_ndcgs, val_hrs, val_ndcgs, train_losses, val_recalls = [], [], [], [], [], []
    best_test_hr, final_test_round = 0, 0
    best_val_recall, best_val_round, rounds_since_best = 0.0, 0, 0
    sparsity = []

    item_commonality = torch.nn.Embedding(num_embeddings=config['num_items'], embedding_dim=config['latent_dim'])
    if config['use_cuda']:
        item_commonality = item_commonality.cuda()

    times = []

    for iteration in range(config['num_round']):

        logging.info('--------------- Round {} starts ! ---------------'.format(iteration + 1))

        if config['alias'] != 'NCF':
            train_data = sample_generator.store_all_train_data(config['num_negative'])
        else:
            train_data = sample_generator.instance_a_train_loader(config['num_negative'], config['batch_size'])

        # 1. Train Phase
        start_time = time.perf_counter()
        train_loss, sparse_value = engine.federatedTrainOneRound(train_data, item_commonality, iteration)

        end_time = time.perf_counter()

        times.append((end_time - start_time))

        logging.info('[{}/{}][{}] Time consuming: {:.4f}'.format(config['dataset'],
                                                                 config['data_file'],
                                                                 config['alias'],
                                                                 (end_time - start_time)))

        loss = sum(train_loss.values()) / len(train_loss.keys())
        train_losses.append(loss)
        sparsity.append(sparse_value)

        logging.info(
            '[Epoch {}/{}][Train] Loss = {:.4f}, Sparsity = {:.4f}'.format(iteration + 1, config['num_round'], loss,
                                                                           sparse_value))



        if config['paper2_eps'] is None:
            # 2. Evaluations on Test set
            hr, ndcg = engine.federatedEvaluate(test_data)

            logging.info(
                '[Epoch {}/{}][Test] HR@{} = {:.4f}, NDCG@{} = {:.4f}'.format(iteration + 1, config['num_round'],
                                                                              config['top_k'], hr, config['top_k'], ndcg))

            test_hrs.append(hr)
            test_ndcgs.append(ndcg)

            # Choose the model has the best performances
            if hr >= best_test_hr:
                best_test_hr = hr
                final_test_round = iteration

            # 3. Evaluations on Validation set
            val_hr, val_ndcg = engine.federatedEvaluate(validate_data)

            logging.info(
                '[Epoch {}/{}][Validation] HR@{} = {:.4f}, NDCG@{} = {:.4f}'.format(iteration + 1, config['num_round'],
                                                                                    config['top_k'], val_hr,
                                                                                    config['top_k'],
                                                                                    val_ndcg))

            val_hrs.append(val_hr)
            val_ndcgs.append(val_ndcg)

        else:
            hr, ndcg, recall = engine.federatedEvaluateFull(
                paper2_data.train_items, paper2_data.val_items, config['top_k'])
            logging.info('[Epoch {}/{}][Val] HR@{} = {:.4f}, NDCG@{} = {:.4f}, Recall@{} = {:.4f}'.format(
                iteration + 1, config['num_round'], config['top_k'], hr,
                config['top_k'], ndcg, config['top_k'], recall))
            val_hrs.append(hr)
            val_ndcgs.append(ndcg)
            val_recalls.append(recall)

            if recall > best_val_recall + config['min_delta']:
                best_val_recall = recall
                best_val_round = iteration + 1
                rounds_since_best = 0
            else:
                rounds_since_best += 1
                if rounds_since_best >= config['patience']:
                    logging.info(
                        '[EarlyStop] no val Recall@{} gain for {} rounds; '
                        'best {:.4f} at round {}; stopping at round {}'.format(
                            config['top_k'], config['patience'],
                            best_val_recall, best_val_round, iteration + 1))
                    break


    # ---- Paper 2: final test evaluation + recommendation export ----
    if config['paper2_eps'] is not None:
        exclude = paper2_data.excludeFor('test')

        test_hr, test_ndcg, test_recall = engine.federatedEvaluateFull(
            exclude, paper2_data.test_items, config['top_k'])
        logging.info(
            '[FINAL][Test] HR@{} = {:.4f}, NDCG@{} = {:.4f}, Recall@{} = {:.4f}'.format(
                config['top_k'], test_hr, config['top_k'], test_ndcg,
                config['top_k'], test_recall))

        recs = engine.federatedRecommend(exclude, config['top_k'])
        export = {paper2_data.user_ids[u]: [paper2_data.item_ids[i] for i in items]
                  for u, items in recs.items()}

        eps_tag = 'nodp' if config['paper2_eps'] == 'nodp' else 'e' + config['paper2_eps']
        export_dir = os.path.join('saved', config['data_file'].split('.')[0],
                                  config['alias'], eps_tag)
        os.makedirs(export_dir, exist_ok=True)
        export_path = os.path.join(
            export_dir, '{}-seed{}.pkl'.format(config['alias'], config['seed']))

        tmp_path = export_path + '.tmp'
        with open(tmp_path, 'wb') as f:
            pickle.dump(export, f)
        os.replace(tmp_path, export_path)

        logging.info('[Export] {} users, top-{} each -> {}'.format(
            len(export), config['top_k'], export_path))



    logging.info('--------------- The model training is finished ---------------')

    logging.info('[{}/{}][{}] Time consuming: {:.4f}'.format(config['dataset'],
                                                             config['data_file'],
                                                             config['alias'],
                                                             sum(times)))

    # use a dict format to save results
    content = config.copy()

    # delete some unuseful key-value
    del content['device_id']
    del content['use_cuda']
    del content['model_dir']

    logging.info(str(content))

    # add some useful key-value
    content['finish_time'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    if config['paper2_eps'] is None:
        content['hr'] = val_hrs[final_test_round]
        content['ndcg'] = val_ndcgs[final_test_round]
    else:
        content['hr'] = val_hrs[-1]
        content['ndcg'] = val_ndcgs[-1]
        content['recall'] = val_recalls[-1]
        content['test_hr'] = test_hr
        content['test_ndcg'] = test_ndcg
        content['test_recall'] = test_recall
        content['best_val_recall'] = best_val_recall
        content['best_val_round'] = best_val_round
        content['stopped_round'] = len(val_recalls)


    # save useful data
    save_path = 'results/{}/{}/{}'.format(content['alias'], content['dataset'], content['type'])
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    result_file = save_path + '/{}.{}.txt'.format(config['dataset'], config['data_file'].split('.')[0])

    with open(result_file, 'a') as file:
        file.write(str(content) + '\n')

    data_file = '{}/[{}]-[{}-{:.2e}-{:.2e}]-[HR{:.4f}-NDCG{:.4f}]-[{}].npz'.format(save_path,
                                                                                   content['data_file'].split('.')[0],
                                                                                   config['regular'], content['lambda'],
                                                                                   content['mu'], content['hr'],
                                                                                   content['ndcg'],
                                                                                   content['comment'])

    np.savez(data_file, test_hrs=test_hrs, test_ndcgs=test_ndcgs, val_hrs=val_hrs, val_ndcgs=val_ndcgs,
         val_recalls=val_recalls, train_losses=train_losses, sparsity=sparsity)

    logging.info('hit_list: {}'.format(test_hrs))
    logging.info('ndcg_list: {}'.format(test_ndcgs))

    if config['paper2_eps'] is None:
        notice = 'Best test hr: {:.4f}, ndcg: {:.4f} at round {}'.format(test_hrs[final_test_round],
                                                                         test_ndcgs[final_test_round], final_test_round)
    else:
        notice = 'Paper2 mode (eps={}): final-round val HR@{} = {:.4f}, NDCG@{} = {:.4f}, Recall@{} = {:.4f}'.format(
            config['paper2_eps'], config['top_k'], val_hrs[-1], config['top_k'], val_ndcgs[-1],
            config['top_k'], val_recalls[-1])

    logging.info(notice)

